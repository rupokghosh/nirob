"""Nirob (Bangla for "silent"), the Mac menu bar app. Hold the hotkey: the camera opens. Whisper
a sentence at it and let go. The sentence is typed where the cursor is.

Open "Nirob.app" (made by mac/build.sh), or run this file: python app.py
"""
import json
import os
import plistlib
import queue
import threading
import time
import traceback

from AppKit import (NSApplication, NSApplicationActivationPolicyAccessory, NSBackingStoreBuffered, NSColor, NSEvent,
                    NSEventMaskFlagsChanged, NSEventMaskKeyDown, NSEventMaskLeftMouseDown, NSEventTypeFlagsChanged, NSFont, NSImage, NSMenu, NSMenuItem, NSPanel, NSPasteboard,
                    NSPasteboardTypeString, NSScreen, NSStatusBar, NSStatusWindowLevel, NSTextField,
                    NSVariableStatusItemLength, NSView, NSWindowCollectionBehaviorCanJoinAllSpaces,
                    NSWindowCollectionBehaviorFullScreenAuxiliary, NSWindowCollectionBehaviorStationary,
                    NSWindowStyleMaskBorderless, NSWindowStyleMaskNonactivatingPanel, NSWorkspace)
from ApplicationServices import AXIsProcessTrusted, AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt
from Foundation import NSURL, NSMakeRect, NSObject, NSTimer
from PyObjCTools import AppHelper
from Quartz import (CGEventCreateKeyboardEvent, CGEventKeyboardSetUnicodeString, CGEventPost, CGEventSetFlags,
                    kCGHIDEventTap)

import settings

# Hotkeys: name -> the bit macOS sets in an event's flags while that key (left or right) is down.
KEYS = {"option": 0x80000, "control": 0x40000, "command": 0x100000, "fn": 0x800000}
MODIFIERS = 0x80000 | 0x40000 | 0x100000 | 0x20000 | 0x800000  # those four and Shift
HOLD_SECONDS = 0.2  # the key must be held alone this long, so shortcuts like Option+arrow start nothing
BACKSPACE = 51
MODES = {"lips": "Lips only", "llm": "Local language model", "jev": "Jev", "jev+llm": "Jev and local language model"}
# What the menu bar shows in each state: (picture, the line at the top of the menu).
STATES = {"loading": ("hourglass", "Loading..."),
          "waiting": ("exclamationmark.triangle", ""),  # the line says what is missing
          "ready": ("mouth", f"Hold {settings.HOTKEY} and whisper. Let go to insert."),
          "starting": ("camera", "Opening the camera..."),
          "recording": ("mouth.fill", "Recording. Let go to insert."),  # shown in red
          "thinking": ("ellipsis", "Reading..."),
          "problem": ("exclamationmark.triangle", "")}  # the line says what went wrong; the next press tries again
ACCESSIBILITY = "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
CHOICES = os.path.join(settings.ROOT, "choices.json")  # what was last chosen in the menu
LOG = os.path.join(settings.ROOT, "app.log")
BUNDLE = os.path.join(settings.ROOT, "Nirob.app")
LOGIN = os.path.expanduser("~/Library/LaunchAgents/local.nirob.plist")  # exists = Nirob opens when you log in
# What the pill at the bottom of the screen says in each state: (words, colour of its dot).
PILL = {"starting": ("Opening the camera...", NSColor.systemGrayColor),
        "recording": ("Listening", NSColor.systemRedColor),
        "thinking": ("Reading...", NSColor.systemGrayColor)}


def press(code, text=None):
    """One key going down and up. With text, the key carries that character instead of its own."""
    for down in (True, False):
        event = CGEventCreateKeyboardEvent(None, code, down)
        CGEventSetFlags(event, 0)  # no Option, Shift or Command, even if one is still held
        if text:
            CGEventKeyboardSetUnicodeString(event, len(text), text)
        CGEventPost(kCGHIDEventTap, event)
    time.sleep(0.002)  # some apps drop keys that arrive faster than this


def type_text(text):
    """Type text where the cursor is."""
    for character in text:
        press(0, character)


def copy(text):
    board = NSPasteboard.generalPasteboard()
    board.clearContents()
    board.setString_forType_(text, NSPasteboardTypeString)


def open_at_login(on):
    """macOS runs the programs listed in ~/Library/LaunchAgents when you log in."""
    if on:
        os.makedirs(os.path.dirname(LOGIN), exist_ok=True)
        plistlib.dump({"Label": "local.nirob", "ProgramArguments": ["/usr/bin/open", "-g", BUNDLE], "RunAtLoad": True},
                      open(LOGIN, "wb"))
    elif os.path.exists(LOGIN):
        os.remove(LOGIN)


class Pill:
    """A small dark pill at the bottom of the screen that says what Nirob is doing. It never
    takes the keyboard or the mouse, so the cursor stays where the text will go."""
    HEIGHT, EDGE, DOT = 36, 16, 10

    def __init__(self):
        self.panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 200, self.HEIGHT), NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered, False)
        self.panel.setLevel_(NSStatusWindowLevel)
        self.panel.setOpaque_(False)
        self.panel.setBackgroundColor_(NSColor.clearColor())
        self.panel.setIgnoresMouseEvents_(True)
        self.panel.setHidesOnDeactivate_(False)
        self.panel.setCollectionBehavior_(NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorStationary
                                          | NSWindowCollectionBehaviorFullScreenAuxiliary)  # on every desktop, over full screen apps
        back = self.panel.contentView()
        back.setWantsLayer_(True)
        back.layer().setBackgroundColor_(NSColor.colorWithWhite_alpha_(0.08, 0.92).CGColor())
        back.layer().setCornerRadius_(self.HEIGHT / 2)
        self.dot = NSView.alloc().initWithFrame_(NSMakeRect(self.EDGE, (self.HEIGHT - self.DOT) / 2, self.DOT, self.DOT))
        self.dot.setWantsLayer_(True)
        self.dot.layer().setCornerRadius_(self.DOT / 2)
        self.words = NSTextField.labelWithString_("")
        self.words.setTextColor_(NSColor.whiteColor())
        self.words.setFont_(NSFont.systemFontOfSize_(14))
        back.addSubview_(self.dot)
        back.addSubview_(self.words)
        self.turn = 0  # counts what was shown, so an old "hide later" does not hide something newer

    def say(self, words, colour=NSColor.systemGrayColor, seconds=None):
        """Show words; with seconds, hide again after that long."""
        self.turn += 1
        self.words.setStringValue_(words if len(words) <= 70 else words[:67] + "...")
        self.words.sizeToFit()
        size = self.words.frame().size
        left = self.EDGE + self.DOT + 8
        self.words.setFrameOrigin_((left, (self.HEIGHT - size.height) / 2))
        self.dot.layer().setBackgroundColor_(colour().CGColor())
        screen = (NSScreen.mainScreen() or NSScreen.screens()[0]).visibleFrame()  # the screen you are typing on
        width = left + size.width + self.EDGE
        self.panel.setFrame_display_(NSMakeRect(screen.origin.x + (screen.size.width - width) / 2, screen.origin.y + 48,
                                                width, self.HEIGHT), True)
        self.panel.orderFrontRegardless()
        if seconds:
            AppHelper.callLater(seconds, self.hide, self.turn)

    def hide(self, turn=None):
        if turn in (None, self.turn):
            self.panel.orderOut_(None)


class Bridge(NSObject):
    """macOS calls Objective-C objects back; this one passes the calls on to the app."""

    def clicked_(self, item):
        self.app.actions[item.tag()]()

    def tick_(self, timer):
        self.app.tick()

    def menuNeedsUpdate_(self, menu):
        self.app.fill_menu()


class App:
    def __init__(self):
        self.tool = None
        self.state, self.note = "loading", ""
        self.last = None      # the last result
        self.typed = 0        # how many characters the last result typed, for Undo
        self.monitor = None   # the hotkey listener, once macOS allows it
        self.holding = False  # is the hotkey down, alone?
        self.presses = 0      # counts presses of the hotkey
        self.seen = False     # has any key event arrived yet? (for the log)
        self.used = self.asked = self.began = time.monotonic()
        self.actions = []     # what each menu item does, by the item's tag
        self.pill = Pill()
        self.greeted = False  # has the pill said once that Nirob is ready?
        self.jobs = queue.Queue()
        self.bridge = Bridge.alloc().init()
        self.bridge.app = self
        self.item = NSStatusBar.systemStatusBar().statusItemWithLength_(NSVariableStatusItemLength)
        self.menu = NSMenu.alloc().init()
        self.menu.setAutoenablesItems_(False)
        self.menu.setDelegate_(self.bridge)  # the menu is filled each time it opens
        self.item.setMenu_(self.menu)
        self.show("loading")
        if os.path.exists(CHOICES):
            for name, value in json.load(open(CHOICES)).items():
                setattr(settings, name, value)
        # Typing and the hotkey both need the Accessibility permission. This makes macOS ask for it.
        AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
        threading.Thread(target=self.work, daemon=True).start()
        self.jobs.put(self.load)
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(2.0, self.bridge, "tick:", None, True)

    # ------------------------------------------------------------ the background thread

    def work(self):
        """Everything slow runs here, one job at a time, so the menu bar never freezes."""
        while True:
            job = self.jobs.get()
            try:
                job()
            except Exception as problem:
                traceback.print_exc()
                AppHelper.callAfter(self.show, "problem", str(problem))

    def load(self):
        from tool import Tool  # the slow imports happen here, when the icon is already up
        self.tool = Tool()
        AppHelper.callAfter(self.first)

    def finish(self):
        """The recording is over: read it and type the sentence."""
        from tool import report
        result = self.tool.understand(*self.tool.stop())
        if result.text:
            type_text(result.text + " ")
        self.last, self.typed, self.used = result, len(result.text) + 1 if result.text else 0, time.monotonic()
        print(time.strftime("\n%H:%M:%S"))
        report(result)
        AppHelper.callAfter(self.done, result)

    def done(self, result):
        self.show("ready")
        if result.text:
            self.pill.say(result.text, NSColor.systemGreenColor, 2.5)
        else:
            quiet = settings.WHISPER and not result.heard
            self.pill.say("Did not hear you. Whisper a little louder." if quiet else "Did not catch that",
                          NSColor.systemOrangeColor, 3)

    def choose(self, change):
        """Run a menu choice that can be slow (loading a model, opening the microphone), then remember it."""
        def job():
            change()
            json.dump({"MODE": settings.MODE, "WHISPER": settings.WHISPER}, open(CHOICES, "w"))
        self.jobs.put(job)

    # ------------------------------------------------------------ the main thread

    def show(self, state, note=""):
        changed = (state, note or STATES[state][1]) != (self.state, self.note)
        if changed and state not in PILL:
            print(f"[{state}] {note or STATES[state][1]}")
        if state in PILL:
            self.pill.say(*PILL[state])
        elif state in ("waiting", "problem") and changed:
            self.pill.say(note or STATES[state][1], NSColor.systemOrangeColor, 6)
        elif state == "ready":
            self.pill.hide()
        self.state, self.note = state, note or STATES[state][1]
        no_hotkey_yet = state == "ready" and self.monitor is None
        picture = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
            "exclamationmark.triangle" if no_hotkey_yet else STATES[state][0], "Nirob")
        picture.setTemplate_(True)
        button = self.item.button()
        button.setImage_(picture)
        button.setContentTintColor_(NSColor.systemRedColor() if state == "recording" else None)

    def wake(self):
        """Switch the camera on, and the microphone for whispers. Returns whether that worked;
        before macOS has allowed the camera it does not, and tick() tries again."""
        # Opening a camera lets macOS run other events in between, such as the timer or the hotkey.
        # While the state is "starting" they leave the camera alone.
        self.show("starting")
        try:
            self.tool.wake()
        except Exception as problem:
            self.show("waiting", str(problem))
            return False
        self.used = time.monotonic()
        return True

    def first(self):
        """Right after loading: open the camera once, so macOS asks for its permissions now."""
        if self.wake():
            self.show("ready")
            if not self.greeted:
                self.greeted = True
                self.pill.say(f"Nirob is ready. Hold {settings.HOTKEY} and whisper.", NSColor.systemGreenColor, 4)

    def toggle(self):
        """The one button. Start a recording, or end it and insert the sentence."""
        if self.state == "recording":
            self.show("thinking")
            self.jobs.put(self.finish)
        elif self.state in ("ready", "problem") and self.tool:
            self.asked = time.monotonic()
            self.show("starting")
            # While the camera opens the key may already be let go again; then nothing starts.
            if (self.tool.camera.on or self.wake()) and self.state == "starting":
                self.begin()

    def begin(self):
        """The recording starts with the first real picture, a moment after the camera opens."""
        if self.state != "starting":
            return
        if self.tool.camera.live:
            self.tool.start()
            self.began = time.monotonic()
            self.show("recording")
        elif time.monotonic() - self.asked > 5:
            self.tool.sleep()
            self.show("problem", "The camera gave no picture. Is it covered, or is the room dark?")
        else:
            AppHelper.callLater(0.02, self.begin)

    def rest(self):
        """Camera and microphone off."""
        self.tool.sleep()
        print("Camera off.")

    def tick(self):
        """Every two seconds: pick up permissions the user has just given, end a recording that
        runs too long, and switch the camera off after a rest."""
        now = time.monotonic()
        if self.monitor is None and AXIsProcessTrusted():
            self.monitor = NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
                NSEventMaskFlagsChanged | NSEventMaskKeyDown | NSEventMaskLeftMouseDown, self.key)
            print("The hotkey is on.")
            self.show(self.state, self.note)
        if self.state == "waiting":
            self.first()
        elif self.state == "recording" and now - self.began > settings.MAX_SECONDS:
            self.toggle()
        elif self.state in ("ready", "problem") and self.tool and self.tool.camera.on and now - self.used > settings.REST_SECONDS:
            self.rest()

    def key(self, event):
        """Every press of a modifier key, of any other key and of the mouse, in any app. The
        hotkey counts only while it is held alone: with another key it is a shortcut."""
        if not self.seen:
            self.seen = True
            print("Key presses are arriving.")
        flags = event.modifierFlags() & MODIFIERS
        alone = event.type() == NSEventTypeFlagsChanged and flags == KEYS[settings.HOTKEY]
        if alone and not self.holding:
            self.holding, self.presses = True, self.presses + 1
            print(time.strftime("%H:%M:%S"), "key down while", self.state)
            AppHelper.callLater(HOLD_SECONDS, self.held, self.presses)
        elif not alone and self.holding:
            self.holding = False
            let_go = event.type() == NSEventTypeFlagsChanged and not flags
            print(time.strftime("%H:%M:%S"), "key up while" if let_go else "another key or a click while", self.state)
            if self.state == "recording" and let_go:
                self.toggle()
            elif self.state == "recording":  # it was a shortcut after all: throw the recording away
                self.show("ready")
                self.jobs.put(self.tool.stop)
            elif self.state == "starting":  # let go before the camera was open: nothing is recorded
                self.show("ready")
                if let_go:
                    self.pill.say('Keep holding until it says "Listening"', NSColor.systemOrangeColor, 3)

    def held(self, press):
        """A moment after the hotkey went down: if it is still down, alone, the recording starts."""
        if self.holding and press == self.presses and self.state in ("ready", "problem"):
            self.toggle()

    def undo(self):
        for _ in range(self.typed):
            press(BACKSPACE)
        self.typed = 0

    # ------------------------------------------------------------ the menu

    def add(self, title, action=None, checked=False, menu=None):
        title = title if len(title) <= 90 else title[:87] + "..."
        item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, "clicked:" if action else None, "")
        if action:
            item.setTarget_(self.bridge)
            item.setTag_(len(self.actions))
            self.actions.append(action)
        item.setEnabled_(action is not None)
        item.setState_(1 if checked else 0)
        (menu or self.menu).addItem_(item)
        return item

    def line(self):
        self.menu.addItem_(NSMenuItem.separatorItem())

    def fill_menu(self):
        self.menu.removeAllItems()
        self.actions = []
        self.add(self.note)
        if self.tool and self.state in ("ready", "problem", "recording"):
            self.add("Stop and insert" if self.state == "recording" else "Start", self.toggle)
        if self.tool and self.monitor is None:
            self.add("Allow Nirob under Accessibility...",
                     lambda: NSWorkspace.sharedWorkspace().openURL_(NSURL.URLWithString_(ACCESSIBILITY)))
        if self.last:
            from tool import confidence
            result = self.last
            self.line()
            self.add(f"Typed: {result.text}" if result.text else "Not sure, nothing typed. Click a guess to copy it:")
            for sentence, _ in result.guesses[:3]:
                self.add(f"    Lips: {sentence}", lambda sentence=sentence: copy(sentence))
            if result.heard:
                heard = " ".join(word for word, _ in result.heard)
                self.add(f"    Heard: {heard}", lambda: copy(heard))
            if result.guesses:
                needed = settings.SURE_CONFIDENCE if settings.WHISPER else settings.MIN_CONFIDENCE
                self.add(f"    Lip confidence {confidence(result.guesses):.2f} (lips alone are typed from {needed})")
            if self.typed:
                self.add("Undo the last sentence", self.undo)
        if self.tool and self.state in ("ready", "problem"):
            self.line()
            helpers = NSMenu.alloc().init()
            helpers.setAutoenablesItems_(False)
            for mode, title in MODES.items():
                self.add(title, lambda mode=mode: self.choose(lambda: self.tool.set_mode(mode)), settings.MODE == mode, helpers)
            self.add(f"Helpers: {MODES[settings.MODE]}", lambda: None).setSubmenu_(helpers)
            microphone = f" ({self.tool.mic.name})" if settings.WHISPER and self.tool.mic.name else ""
            self.add("Whisper mode" + microphone, lambda: self.choose(lambda: self.tool.set_whisper(not settings.WHISPER)),
                     settings.WHISPER)
            if self.tool.camera.on:
                self.add("Switch the camera off now", self.rest)
        self.line()
        at_login = os.path.exists(LOGIN)
        self.add("Open when I log in", lambda: open_at_login(not at_login), at_login)
        if os.path.exists(LOG):
            self.add("Show the log", lambda: NSWorkspace.sharedWorkspace().openURL_(NSURL.fileURLWithPath_(LOG)))
        self.add("Quit", lambda: NSApplication.sharedApplication().terminate_(None))


if __name__ == "__main__":
    NSApplication.sharedApplication().setActivationPolicy_(NSApplicationActivationPolicyAccessory)  # menu bar only, no Dock icon
    app = App()
    AppHelper.runEventLoop()
