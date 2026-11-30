#!/bin/sh
# Open a Terminal.app window that streams the iPhone camera (see iphone_camera.command).
# Use this from shells that can't get camera access themselves, such as Claude's.
exec open -a Terminal "$(cd "$(dirname "$0")" && pwd)/iphone_camera.command"
