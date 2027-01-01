"""Build a private Spark kit from the same verified ranking files as optimized-v1."""
import hashlib

import package_optimized as kit

EXTRA = ("kaggle/optimized.py", "kaggle/spark.py", "kaggle/launch_spark.py", "SPARK.md")
OUTPUT = kit.ROOT/"results/tinystories/spark-kit/NCM-Spark-v1.zip"


if __name__ == "__main__":
    data = kit.bundle(extra=EXTRA)
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    OUTPUT.write_bytes(data)
    print(OUTPUT, hashlib.sha256(data).hexdigest())
