"""
probe_range.py — find the largest block range your endpoint handles for a
topic-filtered getLogs, and time it. Run to size the chunk correctly.
"""
import time
from eth_utils import event_abi_to_log_topic
from aave_config import get_web3, POOL_ADDRESS, POOL_DEPLOY_BLOCK, EVENT_ABIS

w3 = get_web3()
latest = w3.eth.block_number
print("latest block:", latest, "| deploy:", POOL_DEPLOY_BLOCK,
      "| span:", latest - POOL_DEPLOY_BLOCK)

# borrow event, a known active wallet address as topic (owner at position 2)
abi = EVENT_ABIS["Borrow"]
topic0 = "0x" + event_abi_to_log_topic(abi).hex()
addr = "0x773f0d42e418df4165a0a5bb754dc447b652538c"
addr_topic = "0x" + addr.replace("0x","").rjust(64,"0")
topics = [topic0, None, addr_topic]

for span in [10_000, 100_000, 500_000, 1_000_000, 2_000_000]:
    lo = latest - span
    t0 = time.time()
    try:
        logs = w3.eth.get_logs({"fromBlock": lo, "toBlock": latest,
                                "address": POOL_ADDRESS, "topics": topics})
        dt = time.time() - t0
        print(f"span={span:>9}  OK  {len(logs)} logs in {dt:.1f}s")
    except Exception as e:
        dt = time.time() - t0
        print(f"span={span:>9}  FAIL in {dt:.1f}s: {str(e)[:90]}")
