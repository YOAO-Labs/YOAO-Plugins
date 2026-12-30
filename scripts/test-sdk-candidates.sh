#!/usr/bin/env bash
set -euo pipefail

root=$PWD
revision=$(git rev-parse HEAD)
bundle=${2:-"$RUNNER_TEMP/python-sdk-candidates"}
released=false
if [[ $bundle == --released ]]; then
	released=true
	unset bundle
fi

# A single local installer owns the disk-heavy stage, not the plugin tests.
cache=
cache_args=()
if [[ ${CI:-} != true || ${YOAO_SDK_WHEEL_OFFLINE:-} == 1 ]]; then
	case "$1" in
	uv-source-contract|libreyolo-python311|ultralytics-yolo-python312|grounded-sam2-python310|sam3-python312|rapidocr-python310|onnxtools-python310)
		cache=${YOAO_SDK_WHEEL_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/yoao/sdk-wheels}
		mkdir -p -m 700 "$cache"
		cache=$(cd "$cache" && pwd -P)
		exec {install_fd}>"$cache/install.lock"
		flock -x "$install_fd"
		cache_args=(--dependency-cache "$cache")
		export UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=1 UV_CONCURRENT_BUILDS=1 MAX_JOBS=2
		;;
	esac
fi

finish_install() {
	if [[ -n ${install_fd:-} ]]; then
		flock -u "$install_fd"
		exec {install_fd}>&-
	fi
}

phase() {
	if $released; then echo "$1" >> "${SDK_PHASE_LOG:?}"; fi
}

sync_project() {
	local project=$1
	shift
	if [[ -n $cache ]]; then
		uv venv --python "$(command -v python)" "$UV_PROJECT_ENVIRONMENT"
		python "$root/scripts/sdk_wheels.py" --cache "$cache" --python "$UV_PROJECT_ENVIRONMENT/bin/python" --project "$project" "$@"
	fi
	local install=()
	if [[ $project == . ]]; then install=(--no-install-project); fi
	uv sync --python "$(command -v python)" --project "$project" --locked "${install[@]}" "$@"
	finish_install
}

install_pins() {
	if [[ -n $cache ]]; then
		python "$root/scripts/sdk_wheels.py" --cache "$cache" --python "$(command -v python)" --project "$(dirname "$1")" --pins "$1"
	else
		uv pip install --python "$(command -v python)" --no-deps --require-hashes -r "$1"
	fi
}

install_plugin() {
	local python=$1 wheel=$2
	if $released; then
		uv pip install --python "$python" --no-index --no-deps "$wheel"
		phase dependencies
		uv pip check --python "$python"
		phase startup
	else
		uv pip install --python "$python" --no-index --no-deps --reinstall "$bundle"/*.whl "$wheel"
	fi
}

case "$1" in
uv-source-contract)
	python -m pip install 'pydantic>=2.5,<3' 'pytest>=8' 'PyYAML>=6,<7'
	if $released; then
	  python -m pip download --no-deps --only-binary=:all: --require-hashes -r scripts/first-party-requirements.lock --dest "$RUNNER_TEMP/catalog-sdk"
	  python -m pip install "$RUNNER_TEMP"/catalog-sdk/*.whl
	elif [[ $# == 2 ]]; then
	  python -m pip install "$bundle"/*.whl
	else
	  python -m pip install --no-deps --require-hashes -r scripts/first-party-requirements.lock
	fi
	for plugin_dir in plugins/inference/* plugins/trainer/*; do
	  if [ -f "$plugin_dir/pyproject.toml" ] && [ -f "$plugin_dir/uv.lock" ]; then
	    echo "Checking uv.lock freshness for $plugin_dir"
	    uv lock --project "$plugin_dir" --check
	  fi
	done
	UV_PROJECT_ENVIRONMENT="$RUNNER_TEMP/rapidocr-venv" sync_project plugins/inference/rapidocr --no-dev --extra cpu
	if $released; then
	  phase dependencies
	  python -m pip check
	  uv pip check --python "$RUNNER_TEMP/rapidocr-venv/bin/python"
	  phase startup
	else
	  uv pip install --python "$RUNNER_TEMP/rapidocr-venv/bin/python" --no-index --no-deps --reinstall "$bundle"/*.whl
	fi
	"$RUNNER_TEMP/rapidocr-venv/bin/python" - <<-'PY'
	from importlib.metadata import distribution
	from pathlib import Path

	weights = list(Path("plugins/inference/rapidocr").rglob("*.onnx"))
	for project in ("rapidocr", "yoao-rapidocr-plugin"):
	    weights.extend(path for path in distribution(project).files if path.suffix == ".onnx")
	assert not weights, weights
	PY
	(
	  cd plugins/inference/rapidocr
	  YOAO_PLUGIN_HOST=127.0.0.1 \
	  YOAO_PLUGIN_EXECUTION_MODE=uv_venv \
	  YOAO_PLUGIN_INSTALLATION_ID=11111111-1111-4111-8111-111111111111 \
	  "$RUNNER_TEMP/rapidocr-venv/bin/python" -c 'import main, onnxruntime, uvicorn; assert main.app'
	)
	phase contract
	python scripts/validate-catalog.py --check
	python -m pytest scripts/test_catalog_artifacts.py -q
	if ! $released; then
	  uv venv --python "$(command -v python)" "$RUNNER_TEMP/attribute-qc-venv"
	  uv pip install --python "$RUNNER_TEMP/attribute-qc-venv/bin/python" \
	    "$bundle"/*.whl ./examples/attribute-qc-inspector 'pytest>=8'
	  "$RUNNER_TEMP/attribute-qc-venv/bin/python" -m pytest -q examples/attribute-qc-inspector/tests
	fi
	;;
libreyolo-python311)
	python -m pip install 'build==1.3.0' 'setuptools==80.9.0' 'wheel==0.45.1' 'hatchling==1.27.0' 'pytest>=8' 'pytest-asyncio>=0.24'
	python scripts/build-plugin-artifacts.py --revision "$revision" --output "$RUNNER_TEMP/publisher" --plugin libreyolo
	python scripts/build-libreyolo-candidate.py --revision "$revision" --output "$RUNNER_TEMP/candidate.tar" "${cache_args[@]}"
	mkdir "$RUNNER_TEMP/candidate"
	tar -xf "$RUNNER_TEMP/candidate.tar" -C "$RUNNER_TEMP/candidate"
	python -m pip install --no-index --find-links "$RUNNER_TEMP/candidate/wheelhouse" --only-binary=:all: --require-hashes -r "$RUNNER_TEMP/candidate/requirements.lock"
	finish_install
	phase dependencies
	python -m pip check
	phase startup
	(
	if ! $released; then
	  python -m pip install --no-index --no-deps --force-reinstall "$bundle"/*.whl
	fi
	cd "$RUNNER_TEMP"
	yoao-libreyolo --help
	yoao-libreyolo-evidence --help
	python -I -c 'import json, site; from pathlib import Path; from importlib.metadata import distribution; from importlib.resources import files; import yoao_libreyolo_plugin, libreyolo_native; assert any(Path(yoao_libreyolo_plugin.__file__).is_relative_to(p) for p in map(Path, site.getsitepackages())); assert any(Path(libreyolo_native.__file__).is_relative_to(p) for p in map(Path, site.getsitepackages())); assert json.loads(files("yoao_libreyolo_plugin").joinpath("controlled-model-assets.json").read_text())["assets"]; assert any(str(f).endswith("LICENSE") and distribution("yoao-libreyolo-plugin").locate_file(f).is_file() for f in distribution("yoao-libreyolo-plugin").files)'
	cd "$root"
	phase contract
	python -m pytest -q plugins/inference/libreyolo/tests scripts/test_build_libreyolo_candidate.py scripts/test_sdk_wheels.py
	)
	;;
ultralytics-yolo-python312)
	export CUDA_VISIBLE_DEVICES=''
	export NVIDIA_VISIBLE_DEVICES=void
	export YOLO_STRICT_OFFLINE='1'
	export PYTHONDONTWRITEBYTECODE='1'
	python -m pip install 'build==1.3.0' 'setuptools==80.9.0' 'wheel==0.45.1'
	python scripts/build-plugin-artifacts.py --revision "$revision" --output "$RUNNER_TEMP/ultralytics-yolo-publisher" --plugin ultralytics-yolo
	cd plugins/inference/ultralytics-yolo
	export UV_PROJECT_ENVIRONMENT="$RUNNER_TEMP/plugin-venv"
	sync_project . --extra dev
	(
	install_plugin "$UV_PROJECT_ENVIRONMENT/bin/python" "$RUNNER_TEMP"/ultralytics-yolo-publisher/yoao_ultralytics_yolo_plugin-*.whl
	cd "$RUNNER_TEMP"
	"$UV_PROJECT_ENVIRONMENT/bin/python" -I -m scripts.prepare_assets --help
	YOAO_PLUGIN_HOST=127.0.0.1 YOAO_PLUGIN_EXECUTION_MODE=uv_venv YOAO_PLUGIN_INSTALLATION_ID=11111111-1111-4111-8111-111111111111 "$UV_PROJECT_ENVIRONMENT/bin/python" -I -c 'import json, site; from pathlib import Path; from importlib.metadata import distribution; from importlib.resources import files; import main; assert any(Path(main.__file__).is_relative_to(p) for p in map(Path, site.getsitepackages())); assert json.loads(files("yolo_plugin").joinpath("pretrained-assets.json").read_text())["assets"]; assert any(str(f).endswith("LICENSE") and distribution("yoao-ultralytics-yolo-plugin").locate_file(f).is_file() for f in distribution("yoao-ultralytics-yolo-plugin").files)'
	"$UV_PROJECT_ENVIRONMENT/bin/python" -I "$root/scripts/check-direct-provider.py" "$root/plugins/inference/ultralytics-yolo/manifest.json"
	)
	phase contract
	uv run --no-sync python -m pytest -q -p no:cacheprovider
	uv run --no-sync python -m unittest discover -s ../../../scripts -p test_selection_descriptor.py -v
	;;
rapidocr-python310)
	export CUDA_VISIBLE_DEVICES=''
	export NVIDIA_VISIBLE_DEVICES=void
	export PYTHONDONTWRITEBYTECODE='1'
	python -m pip install 'build==1.3.0' 'setuptools==80.9.0' 'wheel==0.45.1'
	python scripts/build-plugin-artifacts.py --revision "$revision" --output "$RUNNER_TEMP/rapidocr-publisher" --plugin rapidocr
	python plugins/inference/rapidocr/build-inputs.py "$RUNNER_TEMP/rapidocr-inputs"
	install_pins plugins/inference/rapidocr/requirements-cpu.txt
	uv pip install --python "$(command -v python)" --no-index --no-deps "$RUNNER_TEMP"/rapidocr-inputs/wheels/rapidocr-*.whl
	uv pip install --python "$(command -v python)" --no-deps --require-hashes -r scripts/first-party-requirements.lock
	uv pip install --python "$(command -v python)" 'pytest>=8' 'pytest-asyncio>=0.23'
	finish_install
	(
	install_plugin "$(command -v python)" "$RUNNER_TEMP"/rapidocr-publisher/yoao_rapidocr_plugin-*.whl
	cd "$RUNNER_TEMP"
	python -I -m plugin_assets --help
	YOAO_PLUGIN_HOST=127.0.0.1 YOAO_PLUGIN_EXECUTION_MODE=uv_venv YOAO_PLUGIN_INSTALLATION_ID=11111111-1111-4111-8111-111111111111 python -I -c 'import site; from pathlib import Path; from importlib.metadata import distribution; import main, pretrained_manifest; assert any(Path(main.__file__).is_relative_to(p) for p in map(Path, site.getsitepackages())); assert pretrained_manifest.descriptor()["assets"]; assert any(str(f).endswith("LICENSE") and distribution("yoao-rapidocr-plugin").locate_file(f).is_file() for f in distribution("yoao-rapidocr-plugin").files)'
	python -I "$root/scripts/check-direct-provider.py" "$root/plugins/inference/rapidocr/manifest.json"
	)
	phase contract
	python -m pytest -q -p no:cacheprovider plugins/inference/rapidocr/tests
	;;
onnxtools-python310)
	export CUDA_VISIBLE_DEVICES=''
	export NVIDIA_VISIBLE_DEVICES=void
	export PYTHONDONTWRITEBYTECODE='1'
	python -m pip install 'build==1.3.0' 'setuptools==80.9.0' 'wheel==0.45.1'
	python scripts/build-plugin-artifacts.py --revision "$revision" --output "$RUNNER_TEMP/onnxtools-publisher" --plugin onnxtools
	install_pins plugins/inference/onnxtools/requirements-build.txt
	install_pins plugins/inference/onnxtools/requirements-runtime.txt
	python plugins/inference/onnxtools/install-headless-supervision.py
	uv pip install --python "$(command -v python)" --no-deps --no-build-isolation -r plugins/inference/onnxtools/requirements-vcs.txt
	uv pip install --python "$(command -v python)" --no-deps --require-hashes -r scripts/first-party-requirements.lock
	uv pip install --python "$(command -v python)" 'pytest>=8' 'pytest-asyncio>=0.23'
	finish_install
	(
	install_plugin "$(command -v python)" "$RUNNER_TEMP"/onnxtools-publisher/yoao_onnxtools_plugin-*.whl
	cd "$RUNNER_TEMP"
	python -I -m uvicorn --version
	YOAO_PLUGIN_HOST=127.0.0.1 YOAO_PLUGIN_EXECUTION_MODE=uv_venv YOAO_PLUGIN_INSTALLATION_ID=11111111-1111-4111-8111-111111111111 python -I - <<-'PY'
	import json, os, site, sys
	from importlib.metadata import distribution
	from pathlib import Path
	import main
	from yoao.contracts.inference.plugin import InferenceExtensionManifestV1

	assert any(Path(main.__file__).is_relative_to(p) for p in map(Path, site.getsitepackages()))
	root = Path(sys.prefix) / "share/yoao-onnxtools-plugin"
	assert json.loads((root / "pretrained-model-assets.json").read_text())["assets"]
	dist = distribution("yoao-onnxtools-plugin")
	assert any(str(f).endswith("LICENSE") and dist.locate_file(f).is_file() for f in dist.files)
	manifest = InferenceExtensionManifestV1.model_validate_json((root / "manifest.json").read_bytes())
	target, = (t for t in manifest.extension.runtime_targets if t.execution_mode == "uv_venv")
	os.environ.update(
	    YOAO_PLUGIN_ID=manifest.plugin_id,
	    YOAO_PLUGIN_VERSION=manifest.version,
	    YOAO_PLUGIN_ASSET_MANIFEST_SHA256=target.asset_manifest_sha256,
	    YOAO_PLUGIN_DATA_DIR=os.getcwd(),
	)
	main._validate_uv_installation()
	PY
	python -I "$root/scripts/check-direct-provider.py" "$root/plugins/inference/onnxtools/manifest.json"
	)
	phase contract
	python -m pytest -q -p no:cacheprovider plugins/inference/onnxtools/tests
	;;
grounded-sam2-python310)
	export CUDA_VISIBLE_DEVICES=''
	export NVIDIA_VISIBLE_DEVICES=void
	export HF_HUB_OFFLINE='1'
	export TRANSFORMERS_OFFLINE='1'
	export PYTHONDONTWRITEBYTECODE='1'
	python -m pip install 'build==1.3.0' 'setuptools==70.3.0' 'wheel==0.45.1'
	python scripts/build-plugin-artifacts.py --revision "$revision" --output "$RUNNER_TEMP/grounded-sam2-publisher" --plugin grounded-sam2
	cd plugins/inference/grounded-sam2
	export UV_PROJECT_ENVIRONMENT="$RUNNER_TEMP/plugin-venv"
	sync_project . --extra dev
	(
	install_plugin "$UV_PROJECT_ENVIRONMENT/bin/python" "$RUNNER_TEMP"/grounded-sam2-publisher/yoao_grounded_sam2_plugin-*.whl
	cd "$RUNNER_TEMP"
	"$UV_PROJECT_ENVIRONMENT/bin/python" -I -m uvicorn --version
	YOAO_PLUGIN_HOST=127.0.0.1 YOAO_PLUGIN_EXECUTION_MODE=uv_venv YOAO_PLUGIN_INSTALLATION_ID=11111111-1111-4111-8111-111111111111 "$UV_PROJECT_ENVIRONMENT/bin/python" -I -c 'import json, site; from pathlib import Path; from importlib.metadata import distribution; from importlib.resources import files; import main; assert any(Path(main.__file__).is_relative_to(p) for p in map(Path, site.getsitepackages())); assert json.loads(files("grounded_sam2_plugin").joinpath("pretrained-assets.json").read_text())["assets"]; assert any(str(f).endswith("LICENSE") and distribution("yoao-grounded-sam2-plugin").locate_file(f).is_file() for f in distribution("yoao-grounded-sam2-plugin").files)'
	"$UV_PROJECT_ENVIRONMENT/bin/python" -I "$root/scripts/check-direct-provider.py" "$root/plugins/inference/grounded-sam2/manifest.json"
	)
	phase contract
	uv run --no-sync python -m pytest -q -p no:cacheprovider
	;;
sam3-python312)
	export CUDA_VISIBLE_DEVICES=''
	export NVIDIA_VISIBLE_DEVICES=void
	export HF_HUB_OFFLINE='1'
	export TRANSFORMERS_OFFLINE='1'
	export PYTHONDONTWRITEBYTECODE='1'
	python -m pip install 'build==1.3.0' 'setuptools==80.9.0' 'wheel==0.45.1'
	python scripts/build-plugin-artifacts.py --revision "$revision" --output "$RUNNER_TEMP/sam3-publisher" --plugin sam3
	git submodule update --init --depth 1 -- plugins/inference/sam3/vendor/sam3
	cd plugins/inference/sam3
	patch --batch --forward --fuzz=0 -d vendor/sam3 -p1 --input="$PWD/patches/0001-request-scoped-autocast.patch"
	export UV_PROJECT_ENVIRONMENT="$RUNNER_TEMP/plugin-venv"
	sync_project . --extra dev
	(
	install_plugin "$UV_PROJECT_ENVIRONMENT/bin/python" "$RUNNER_TEMP"/sam3-publisher/yoao_sam3_plugin-*.whl
	cd "$RUNNER_TEMP"
	"$UV_PROJECT_ENVIRONMENT/bin/python" -I -m uvicorn --version
	YOAO_PLUGIN_HOST=127.0.0.1 YOAO_PLUGIN_EXECUTION_MODE=uv_venv YOAO_PLUGIN_INSTALLATION_ID=11111111-1111-4111-8111-111111111111 "$UV_PROJECT_ENVIRONMENT/bin/python" -I -c 'import json, site; from pathlib import Path; from importlib.metadata import distribution; from importlib.resources import files; import main; assert any(Path(main.__file__).is_relative_to(p) for p in map(Path, site.getsitepackages())); assert json.loads(files("sam3_plugin").joinpath("pretrained-assets.json").read_text())["assets"]; assert any(str(f).endswith("LICENSE") and distribution("yoao-sam3-plugin").locate_file(f).is_file() for f in distribution("yoao-sam3-plugin").files)'
	"$UV_PROJECT_ENVIRONMENT/bin/python" -I "$root/scripts/check-direct-provider.py" "$root/plugins/inference/sam3/manifest.json"
	)
	phase contract
	uv run --no-sync python -m pytest -q -p no:cacheprovider
	;;
trainer-ultralytics-yolo-python312|trainer-libreyolo-python312)
	export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1
	name=${1#trainer-}
	name=${name%-python312}
	project=plugins/trainer/$name
	bin=$RUNNER_TEMP/venv-$name/bin
	python -m venv "$RUNNER_TEMP/venv-$name"
	extra=()
	if [[ $name == ultralytics-yolo ]]; then extra=(pillow numpy); fi
	"$bin/python" -m pip install --upgrade pip 'setuptools>=68' wheel 'pytest>=8' 'pydantic>=2.5' pyyaml "${extra[@]}"
	if [[ $# == 2 ]] && ! $released; then
	  "$bin/python" -m pip install --no-index --no-deps "$bundle"/yoao_plugin_sdk-*.whl
	else
	  "$bin/python" -m pip install --no-deps --require-hashes -r scripts/plugin-sdk-requirements.lock
	fi
	"$bin/python" -m pip wheel --no-deps --no-build-isolation -w "$RUNNER_TEMP/wheels" "$project"
	"$bin/python" -m pip install --no-deps "$RUNNER_TEMP/wheels"/yoao_trainer_${name//-/_}-*.whl
	if $released; then
	  phase dependencies
	  "$bin/python" -m pip check
	  phase startup
	fi
	"$bin/yoao-plugin" validate "$project/manifest.json"
	"$bin/yoao-plugin" trainer check --manifest "$project/manifest.json" --entrypoint "$bin/yoao-trainer-$name" --skip-train > "$RUNNER_TEMP/$name-check.json"
	"$bin/yoao-trainer-$name" describe > "$RUNNER_TEMP/$name-capabilities.json"
	phase contract
	"$bin/pytest" -q "$project/tests"
	;;
*) echo "Unknown candidate suite: $1" >&2; exit 2 ;;
esac
