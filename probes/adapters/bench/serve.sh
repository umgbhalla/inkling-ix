#!/bin/bash
# usage: serve.sh plain|opencode|low|half   starts the server on port 8484. low = plain at thinking effort 0.2, half = half pi + half opencode
A=/path/to/adapters; E=0.9
case $1 in
plain) M=/path/to/models/Inkling-2-Mini-Instruct B=/path/to/inkling-ix/engine/build-instruct;;
low) M=/path/to/models/Inkling-2-Mini-Instruct B=/path/to/inkling-ix/engine/build-instruct E=0.2;;
opencode) M=$A/models/opencode B=$A/build-opencode;;
half) M=$A/models/half B=$A/build-half;;
*) exit 2;; esac
export IX_DRAFTER=/path/to/models/Inkling-2-Mini-DFlash2-RedHat/model.safetensors
exec uv run --no-project -q --with tokenizers==0.23.1 python /path/to/inkling-ix/cli/serve.py --model $M --build $B --effort $E
