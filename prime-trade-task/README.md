# Minimal MLOps Batch Signal Pipeline

A deterministic, reproducible batch processing pipeline that ingests OHLCV market data, computes a moving window technical baseline parameter, and writes out highly structured evaluation runtime metrics alongside structured process execution tracking sheets.

## Local Execution Instructions

Ensure you have dependencies locally available:
```bash
pip install -r requirements.txt