#!/bin/bash
# Fetch llama.cpp source at the exact commit of the server binary, for convert_lora_to_gguf.py.
export PYTHONIOENCODING=utf-8
cd /mnt/d
if [ ! -d llama.cpp-src ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp llama.cpp-src 2>&1 | tail -1
fi
cd llama.cpp-src && git fetch -q origin 2>&1 | tail -1; git checkout -q dde879bc4 2>&1 | tail -2
git log --oneline -1
ls convert_lora_to_gguf.py gguf-py >/dev/null && echo "converter present"
/opt/swe/bin/pip install -q -e ./gguf-py 2>&1 | tail -1
/opt/swe/bin/python -c "import gguf; print('gguf', gguf.__version__ if hasattr(gguf,'__version__') else 'ok')"
grep -n -i "gemma4\|Gemma4" convert_hf_to_gguf.py | head -5
/opt/swe/bin/python -c "import swegemma; print('harness still OK')"
