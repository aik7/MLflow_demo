#!/bin/bash

# Check if a port number was provided
if [ -z "$1" ]; then
    echo "Usage: $0 <port>"
    exit 1
fi

PORT=$1

# Kill the process using that port
kill -9 $(lsof -t -i:$PORT) 2>/dev/null

if [ $? -eq 0 ]; then
    echo "Killed process on port $PORT"
else
    echo "No process found on port $PORT"
fi

