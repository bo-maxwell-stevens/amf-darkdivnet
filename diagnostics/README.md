# Diagnostics

`run_amf_d122_audit.py` is an isolated D122N1 sensitivity audit. It reads the merged metadata directly, bypassing the primary model loader's D122N1 exclusion, and writes results only to `diagnostics/amf_audit_output/` by default.

Run it from the repository root:

```bash
conda run -n amf-darkdivnet python diagnostics/run_amf_d122_audit.py
```

The audit deliberately reuses the recorded fixed parameters from the current AMF model metrics files. Its outputs are diagnostic only and must not replace retuned primary-analysis estimates.
