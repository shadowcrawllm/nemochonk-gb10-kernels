# How results get into this repository

The repository follows our work: every new finding is a small commit of its own.

1. **One finding, one commit.** It changes the row in the results table of `DETAILS.md` and `DETAILS.de.md`, and `README.md` and `README.de.md` once it is in use and measured, adds a line to `CHANGELOG.md`, and, if the deployed state changes, updates both change documents, `config/` and the patch.
2. **Every number carries its kind.** *Measured* needs the whole model, at least two starts per side and the range. One kernel alone is a *kernel test*. A run disturbed by other programs is *provisional* until it has been repeated. Everything else is *calculated*.
3. **Patches move with their state.** Measured but not deployed: `patches/pending/`. Deployed: `patches/`, next free number. Removed from use: the patch goes, the row moves to "Did not work" with the reason.
4. **Nothing disappears quietly.** A wrong number is corrected in place and named as a correction in the changelog. If an acceptance rule was changed after seeing the result, the entry says so.
5. **Never included:** model weights, private texts or counts made from them, credentials, private paths and names.
6. **Before every push** the patches must apply to a fresh fork, both README versions must carry the same numbers, and the scan for secrets and private names must be clean.
