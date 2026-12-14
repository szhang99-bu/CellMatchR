#!/bin/bash

# Finder opens this command in a dedicated Terminal session for the .app.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/launch_cellmatchr.command" --close-launch-terminal
