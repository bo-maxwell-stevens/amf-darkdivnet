# Metadata Rebuild Comparison

## Shape

- Old rows/cols: 99 / 128
- New rows/cols: 99 / 129
- Shared columns: 128
- New-only columns: 1
- Old-only columns: 0

## New Columns

- `amf_prop_reads_cultured`

## Regression checks on unchanged columns

| column | n_overlap | pearson_r | mae |
|---|---:|---:|---:|
| amf_mean_bai_log_present | 89 | 1.000000 | 0 |
| amf_cwm_bai_log_reads | 89 | 1.000000 | 0 |
| amf_prop_reads_strong_rhizophilic | 89 | 1.000000 | 0 |
| amf_prop_reads_strong_edaphophilic | 89 | 1.000000 | 0 |

## New metric availability

| column | non-null count |
|---|---:|
| amf_prop_reads_cultured | 89 |
| amf_log_prop_cultured | 89 |
