Read the file `transcription.txt` in the project root. This contains speech-to-text output from Gladys, a voice dictation system.

If the file is empty or missing, reply: "No transcription found. Say 'Okay Gladys' to start dictating, then 'Stop listening' to save."

Otherwise, parse the transcription for a "Gladys [intent]" prefix to determine what action to take:

## Intent routing

| Prefix | Action |
|--------|--------|
| **Gladys write** ... | Write new code, script, or file as described |
| **Gladys fix** ... | Fix the bug or error described |
| **Gladys refactor** ... | Refactor the code as described |
| **Gladys add** ... | Add the feature described |
| **Gladys remove** ... | Remove the code/functionality described |
| **Gladys update** ... | Modify existing code as described |
| **Gladys explain** ... | Explain the code or concept described |
| **Gladys find** ... | Search the codebase for what's described |
| **Gladys review** ... | Review the code described for issues |
| **Gladys test** ... | Write or run tests as described |
| **Gladys note** ... | Just display the text cleanly (no code action) |
| **Gladys remember** ... | Save the information to memory |
| **Gladys summarize** ... | Summarize the file or concept described |
| **Gladys commit** ... | Commit current changes with the described message |
| **Gladys plan** ... | Plan an implementation approach for what's described |
| *(no prefix)* | Treat the full text as a general instruction and act on it |

## After processing

After you have read and understood the transcription, clear the file by writing an empty string to `transcription.txt`. Then carry out the requested action.

## Example

If `transcription.txt` contains:
```
Gladys write a Python function that calculates fibonacci numbers
```

Then:
1. Clear `transcription.txt`
2. Write a fibonacci function in Python
