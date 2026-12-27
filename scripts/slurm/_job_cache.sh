#!/bin/bash
# Source before any Conda hook or container wrapper. Both acceptance arms of a
# single job use the same directory. The EXIT trap in _job_log.sh owns cleanup.
_creditpfn_cache_helper="${BASH_SOURCE[0]%/*}/../../src/utils/job_cache.py"
_creditpfn_system_python="${CREDITPFN_SYSTEM_PYTHON:-/usr/bin/python3}"

_creditpfn_route_caches() {
    local setting
    while IFS= read -r setting; do
        setting="${setting%$'\r'}"
        export "$setting" "APPTAINERENV_$setting" "SINGULARITYENV_$setting" || return
    done <<< "$_creditpfn_cache_settings"
    export WANDB_MODE=disabled APPTAINERENV_WANDB_MODE=disabled SINGULARITYENV_WANDB_MODE=disabled
    export APPTAINER_CACHEDIR="$_creditpfn_cache/image-cache" APPTAINER_TMPDIR="$_creditpfn_cache/image-tmp"
    export SINGULARITY_CACHEDIR="$APPTAINER_CACHEDIR" SINGULARITY_TMPDIR="$APPTAINER_TMPDIR"
    # --cleanenv needs both the injected variables and access to the host directory.
    local key
    for key in APPTAINER_BINDPATH SINGULARITY_BINDPATH; do
        case ",${!key-}," in
            *,"$_creditpfn_cache",*) ;;
            *) export "$key=${!key-}${!key:+,}$_creditpfn_cache" || return ;;
        esac
    done
}

_creditpfn_verify_caches() {
    # Use the selected interpreter, including its actual TykkY/Apptainer entry point.
    "$1" -IBS "$_creditpfn_cache_helper" verify "$_creditpfn_cache" "${@:2}"
}

if [[ -z "${_creditpfn_cache:-}" ]]; then
    _creditpfn_cache=$("$_creditpfn_system_python" -IBS "$_creditpfn_cache_helper" create) || return
    _creditpfn_cache="${_creditpfn_cache%$'\r'}"
    echo "Owned disposable job cache: $_creditpfn_cache"
fi
_creditpfn_cache_settings=$("$_creditpfn_system_python" -IBS "$_creditpfn_cache_helper" routes "$_creditpfn_cache") || return
_creditpfn_route_caches || return
