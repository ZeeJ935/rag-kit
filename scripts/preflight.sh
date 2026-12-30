#!/bin/bash
# Checks a Mac against the project requirements. Changes nothing.

report() { printf '%-5s %-14s %s\n' "$1" "$2" "$3"; }

chip=$(sysctl -n machdep.cpu.brand_string)
ram=$(( $(sysctl -n hw.memsize) / 1073741824 ))
if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ]; then
    report OK "Chip" "$chip"
    if [ "$ram" -ge 24 ]; then
        report OK "Memory" "$ram GB, set RAG_PROFILE=apple_24gb"
    elif [ "$ram" -ge 16 ]; then
        report WARN "Memory" "$ram GB, set RAG_PROFILE=apple_16gb"
    else
        report FAIL "Memory" "$ram GB, too small for local models"
    fi
else
    report FAIL "Chip" "$chip, local models need Apple Silicon"
fi

free=$(df -k "$HOME" | awk 'NR==2 {print int($4 / 1048576)}')
if [ "$free" -ge 80 ]; then report OK "Disk" "$free GB free"
else report WARN "Disk" "$free GB free, 80 or more recommended"; fi

for tool in git uv docker ollama; do
    if command -v "$tool" >/dev/null 2>&1; then
        report OK "$tool" "$("$tool" --version 2>&1 | head -n 1)"
    else
        report FAIL "$tool" "missing"
    fi
done

if command -v docker >/dev/null 2>&1; then
    mem=$(docker info --format '{{.MemTotal}}' 2>/dev/null)
    if [ -n "$mem" ] && [ "$mem" -gt 0 ] 2>/dev/null; then
        report OK "Docker engine" "running, $(( mem / 1073741824 )) GB"
    else
        report FAIL "Docker engine" "not running, start Docker Desktop"
    fi
fi
