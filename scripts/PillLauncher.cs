// Windowed entry point for Freefall. Build with csc /target:winexe /out:Freefall-Pill.exe scripts\PillLauncher.cs
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

class PillLauncher {
    [STAThread]
    static int Main() {
        string dir = AppDomain.CurrentDomain.BaseDirectory;
        string log = Path.Combine(dir, "Freefall-Pill.log");
        try {
            string python = Path.Combine(dir, @".venv\Scripts\pythonw.exe");
            string entry = Path.Combine(dir, @"scripts\pill.py");
            if (!File.Exists(entry)) throw new FileNotFoundException(entry);
            var info = new ProcessStartInfo(python, "\"" + entry + "\"");
            info.UseShellExecute = false;
            info.WorkingDirectory = dir;
            using (var app = Process.Start(info)) {
                if (app.WaitForExit(1800) && app.ExitCode != 0)
                    throw new Exception("pythonw.exe exit code " + app.ExitCode);
            }
            return 0;
        } catch (Exception e) {
            try { File.AppendAllText(log, DateTime.Now.ToString("s") + " " + e + Environment.NewLine); }
            catch (IOException) {}
            catch (UnauthorizedAccessException) {}
            MessageBox.Show(e.Message + "\n" + log, "Freefall", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
