import subprocess
import sys

def start_server():
    subprocess.run([sys.executable, "server.py"])

if __name__ == "__main__":
    start_server()
