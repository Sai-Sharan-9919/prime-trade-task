import os
import sys
import time
import json
import argparse
import logging
import random
import numpy as np
import pandas as pd
import yaml

def write_metrics(path, data):
    """Ensures a metrics JSON file is written under all circumstances."""
    try:
        with open(path, 'w') as f:
            json.dump(data, f, indent=4)
    except Exception as e:
        print(f"Critical error writing metrics file: {e}", file=sys.stderr)

def main():
    start_time = time.time()
    
    # 1. Setup CLI Arguments
    parser = argparse.ArgumentParser(description="MLOps Batch Signal Pipeline")
    parser.add_argument("--input", required=True, help="Path to input data.csv")
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--output", required=True, help="Path to output metrics.json")
    parser.add_argument("--log-file", required=True, help="Path to output run.log")
    args = parser.parse_args()

    # 2. Setup Logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(args.log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logging.info("Job started.")
    
    # Defaults for error state fallbacks
    config_version = "unknown"
    config_seed = None
    
    try:
        # 3. Load & Validate Config
        if not os.path.exists(args.config):
            raise FileNotFoundError(f"Config file not found at: {args.config}")
            
        logging.info(f"Loading config from {args.config}")
        with open(args.config, 'r') as f:
            try:
                config = yaml.safe_load(f)
            except yaml.YAMLError as ye:
                raise ValueError(f"Invalid YAML format: {ye}")

        if not config:
            raise ValueError("Config file is empty.")

        # Validate required fields
        required_fields = ['seed', 'window', 'version']
        for field in required_fields:
            if field not in config:
                raise ValueError(f"Missing required config field: '{field}'")

        config_version = str(config['version'])
        config_seed = config['seed']
        window = config['window']
        
        logging.info(f"Config loaded + validated. version={config_version}, seed={config_seed}, window={window}")

        # Set Deterministic Seeds
        random.seed(config_seed)
        np.random.seed(config_seed)

        # 4. Load & Validate Dataset
        if not os.path.exists(args.input):
            raise FileNotFoundError(f"Input file not found at: {args.input}")

        logging.info(f"Loading dataset from {args.input}")
        try:
            if os.path.getsize(args.input) == 0:
                raise ValueError("Input CSV file is empty.")
            df = pd.read_csv(args.input)
        except pd.errors.EmptyDataError:
            raise ValueError("Input CSV file contains headers but no data or is empty.")
        except Exception as ce:
            raise ValueError(f"Invalid CSV format: {ce}")

        logging.info(f"Rows loaded: {len(df)}")
        if len(df) == 0:
            raise ValueError("Dataset has 0 rows.")

        if 'close' not in df.columns:
            raise ValueError("Missing required column: 'close'")

        # 5. Feature Engineering (Rolling Mean & Signal)
        logging.info("Computing rolling mean on close.")
        df['close'] = pd.to_numeric(df['close'], errors='coerce')
        if df['close'].isnull().all():
            raise ValueError("Column 'close' contains no valid numeric data.")

        df['rolling_mean'] = df['close'].rolling(window=window).mean()

        logging.info("Generating binary signal.")
        valid_mask = df['rolling_mean'].notnull()
        df['signal'] = 0
        df.loc[valid_mask, 'signal'] = np.where(df.loc[valid_mask, 'close'] > df.loc[valid_mask, 'rolling_mean'], 1, 0)

        if valid_mask.sum() > 0:
            signal_rate = float(df.loc[valid_mask, 'signal'].mean())
        else:
            signal_rate = 0.0

        latency_ms = int((time.time() - start_time) * 1000)
        
        # 6. Generate Success Metrics
        success_metrics = {
            "version": config_version,
            "rows_processed": len(df),
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": max(1, latency_ms),
            "seed": config_seed,
            "status": "success"
        }
        
        logging.info(f"Metrics summary: {success_metrics}")
        write_metrics(args.output, success_metrics)
        
        print(json.dumps(success_metrics, indent=4))
        logging.info("Job completed successfully. Status: success")
        sys.exit(0)

    except Exception as e:
        error_msg = str(e)
        logging.error(f"Validation or Runtime Error encountered: {error_msg}")
        
        error_metrics = {
            "version": config_version,
            "status": "error",
            "error_message": error_msg
        }
        
        write_metrics(args.output, error_metrics)
        print(json.dumps(error_metrics, indent=4))
        logging.info("Job ended. Status: error")
        sys.exit(1)

if __name__ == "__main__":
    main()