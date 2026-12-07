Assignment 1: Detecting Scientific Conflicts with Prompting

1. Requirements
Python 3.9 or newer
A free Gemini API key from https://aistudio.google.com

Install the one required package:
 ---> pip install requests
 
2. Folder layout
run1.py
papers/
    pair1_a.txt   pair1_b.txt
    pair2_a.txt   pair2_b.txt
    pair3_a.txt   pair3_b.txt
gold/
    lastname-pair1.json   lastname-pair2.json   lastname-pair3.json
   
papers/ holds the text of each paper (abstract or main sections) as UTF-8 .txt files.
gold/ holds the gold-label JSON files. Each file name must match the pair_id in the PAIRS list at the top of run1.py.

4. Set your API key

Windows (PowerShell):
--> $env:GEMINI_API_KEY = "your_key_here"

macOS / Linux:
--> export GEMINI_API_KEY="your_key_here"

Do not write the key into the code or commit it to Git.

4. Run

Use the same terminal window where you set the key:

--> python run1.py

Each finished call prints a line such as done: lastname-pair1 / zero_shot. If the server is busy, the script waits and retries automatically.

5. Output

*IF AN OUTPUT FOLDER IS ALREADY PRESENT IN THE FOLDER PLEASE DELETE IT AND THEN RUN THE CODE*

A folder outputs/ is created with:

one JSON file per pair and strategy, e.g. lastname-pair1_zero_shot.json
all_results.json with all six results together

Running the script again overwrites the files in outputs/.

6. Settings

At the top of run1.py you can change:

MODEL: the Gemini model name (check ai.google.dev/gemini-api/docs/models if you get a 404 error)
PAIRS: the names of your paper files and pair IDs
MAX_CHARS: how much text of each paper is sent to the model
