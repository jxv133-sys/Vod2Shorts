# GPU transcription

Status: approved in chat ("You can do GPU transcription if you want"); the
details below are the builder's calls.

## Why

Transcribing long VODs on the app's CPU is the slowest stage, and a GPU
machine is already on the network running Ollama. A GPU also makes the most
accurate models practical, which gives better captions and better picks.

## Approaches

1. **Use an existing Whisper server with the OpenAI-style API** (picked).
   Speaches runs in one Docker command, uses the same Whisper engine as the
   local path, and downloads and unloads models by itself.
2. Write our own server for the GPU machine: more to build and keep running,
   for the same result.
3. Run the whole app on the GPU machine: moves storage and the web page too.

## Design

- `WHISPER_URL` in `.env` turns it on, like `OLLAMA_HOST`. Empty means local.
- `whisper_model` still chooses the size. `WHISPER_SERVER_MODEL` names a model
  directly, for servers with other model names.
- Audio is sent in pieces of up to 10 minutes, cut at a quiet moment, so
  progress moves, a cancel takes effect between pieces, and one lost
  connection doesn't lose the VOD.
- If the server can't be reached, the job fails and says so. It never falls
  back to the CPU: that would turn minutes into hours without telling anyone.
- A model missing on the server is downloaded there once.
- `/settings show` and the Settings page show the address.
- Finished transcripts use the same cache as local ones.
