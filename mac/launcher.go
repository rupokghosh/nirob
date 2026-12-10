// The launcher inside "Nirob.app". macOS starts this small program when the app is
// opened. It starts the Python tool and waits for it, so camera, microphone and accessibility
// permission belong to "Nirob" and not to a terminal.
package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
)

var project string // the tool's folder; build.sh fills it in

func main() {
	log, err := os.Create(filepath.Join(project, "app.log"))
	if err != nil {
		os.Exit(1)
	}
	tool := exec.Command(filepath.Join(project, ".venv", "bin", "python"), "-u", filepath.Join(project, "app.py"))
	tool.Dir = project
	tool.Stdout, tool.Stderr = log, log
	if err := tool.Run(); err != nil {
		fmt.Fprintln(log, "The tool stopped:", err)
		os.Exit(1)
	}
}
