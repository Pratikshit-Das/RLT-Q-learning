#!/bin/bash
echo "Installing dependencies..."
pip install flask flask-cors

echo ""
echo "Starting Traffic Q-Learning backend..."
echo "Open index.html in your browser after this starts."
echo ""
python app.py
