#!/usr/bin/env node
const { spawn } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const root = path.resolve(__dirname, "..");
const ext = process.platform === "win32" ? ".exe" : "";
const releaseBin = path.join(root, "target", "release", `creamy-router${ext}`);
const debugBin = path.join(root, "target", "debug", `creamy-router${ext}`);

let cmd = "cargo";
let args = ["run", "--release"];

if (fs.existsSync(releaseBin)) {
  cmd = releaseBin;
  args = [];
} else if (fs.existsSync(debugBin)) {
  cmd = debugBin;
  args = [];
}

const child = spawn(cmd, args, { cwd: root, stdio: "inherit" });
child.on("exit", (code) => process.exit(code ?? 0));
