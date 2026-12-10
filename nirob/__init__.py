"""The Nirob pipeline: camera and microphone in, a sentence out.

    settings.py   every setting in one place
    camera.py     the webcam
    mic.py        the microphone (whisper mode)
    mouth.py      finds the face and cuts out the mouth
    lipreader.py  the lip-reading network and its beam search
    hear.py       sends a whisper to the speech service
    judges.py     Jev and a local language model pick among the lip reader's guesses
    tool.py       ties the steps together, in any of the four modes
"""
