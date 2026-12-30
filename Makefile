PYTHON ?= python3
BLENDER ?= blender

.PHONY: all terrain vehicles audio audio-sfx blender previews clean

all: terrain vehicles audio blender

terrain:
	$(PYTHON) terrain/generate_terrain.py --out-dir out/tsets_hd

vehicles:
	$(PYTHON) vehicles/generate_haulers.py --out-dir out/robots

audio:
	$(PYTHON) audio/generate_audio.py --out-dir out/audio

audio-sfx:
	$(PYTHON) audio/generate_audio.py --out-dir out/audio --sfx-only

blender:
	$(BLENDER) -b -P blender/render_structure.py -- --out-dir out/blender_structure --samples 64
	$(BLENDER) -b -P blender/render_isometric_props.py -- --out-dir out/blender_props --samples 48

previews:
	$(PYTHON) terrain/generate_terrain.py --out-dir out/tsets_hd --preview docs/previews/terrain_overview.png --closeups-dir docs/previews
	$(PYTHON) vehicles/generate_haulers.py --out-dir out/robots --preview-dir docs/previews
	$(BLENDER) -b -P blender/render_structure.py -- --out-dir out/blender_structure --samples 48 --preview-out docs/previews/blender_structure.png
	$(BLENDER) -b -P blender/render_isometric_props.py -- --out-dir out/blender_props --samples 32 --preview-out docs/previews/blender_props.png

clean:
	rm -rf out
