"""
config.py -- all hyperparameters in one place.

Every field can be overridden by an environment variable of the same name
(upper-cased):

    EPOCHS=50 BATCH_SIZE=128 MODE=straggler bash launch_cifar10.sh
"""
import os
from dataclasses import dataclass, field
from typing import Optional


def _env(key: str, default):
    val = os.environ.get(key.upper())
    if val is None:
        return default
    if isinstance(default, bool):
        return val.lower() in ('1', 'true', 'yes', 'on')
    try:
        return type(default)(val)
    except (ValueError, TypeError):
        return default


@dataclass
class AdapCCConfig:
    # ── AdapCC backend ────────────────────────────────────────────────────────
    socket_port:      str = field(default_factory=lambda: _env('SOCKET_PORT',      '5000'))
    entry_point:      int = field(default_factory=lambda: _env('ENTRY_POINT',      -1))
    strategy_file:    str = field(default_factory=lambda: _env('STRATEGY_FILE',    './strategy/strategy_test.xml'))
    logical_graph:    str = field(default_factory=lambda: _env('LOGICAL_GRAPH',    './topology/logical_graph_4n.xml'))
    parallel_degree:  int = field(default_factory=lambda: _env('PARALLEL_DEGREE',  4))
    profile_freq:     int = field(default_factory=lambda: _env('PROFILE_FREQ',     500))

    # ── Model / Dataset ───────────────────────────────────────────────────────
    model_name:  str = field(default_factory=lambda: _env('MODEL_NAME', 'vit_b_16'))
    dataset:     str = field(default_factory=lambda: _env('DATASET',    'tiny_imagenet'))
    data_root:   str = field(default_factory=lambda: _env('DATA_ROOT',  './data_cache'))
    num_workers: int = field(default_factory=lambda: _env('NUM_WORKERS', 4))

    # ── Training ──────────────────────────────────────────────────────────────
    epochs:       int   = field(default_factory=lambda: _env('EPOCHS',       2))
    batch_size:   int   = field(default_factory=lambda: _env('BATCH_SIZE',   64))
    lr:           float = field(default_factory=lambda: _env('LR',           2e-5))
    momentum:     float = field(default_factory=lambda: _env('MOMENTUM',     0.9))
    weight_decay: float = field(default_factory=lambda: _env('WEIGHT_DECAY', 1e-2))

    # ── LR Schedule ───────────────────────────────────────────────────────────
    scheduler: str = field(default_factory=lambda: _env('SCHEDULER', 'cosine'))
    gamma:     float = field(default_factory=lambda: _env('GAMMA', 0.1))

    # ── Communication straggler simulation (StragglerInjector, tc mode) ───────
    inject_tc:            bool  = field(default_factory=lambda: _env('INJECT_TC',            True))
    inject_sleep:         bool  = field(default_factory=lambda: _env('INJECT_SLEEP',         False))
    sleep_target_rank:    int   = field(default_factory=lambda: _env('SLEEP_TARGET_RANK',    0))
    sleep_prob_on:        float = field(default_factory=lambda: _env('SLEEP_PROB_ON',        0.30))
    sleep_prob_off:       float = field(default_factory=lambda: _env('SLEEP_PROB_OFF',       0.20))
    sleep_check_interval: int   = field(default_factory=lambda: _env('SLEEP_CHECK_INTERVAL', 10))
    sleep_start_after:    int   = field(default_factory=lambda: _env('SLEEP_START_AFTER',    15))
    sleep_duration_ratio: float = field(default_factory=lambda: _env('SLEEP_DURATION_RATIO', 0.7))
    sleep_seed:           int   = field(default_factory=lambda: _env('SLEEP_SEED',           42))

    # ── TC bandwidth control ──────────────────────────────────────────────────
    tc_interface:        str   = field(default_factory=lambda: _env('TC_INTERFACE',     'enp8s0'))
    throttle_dst_ip:     str   = field(default_factory=lambda: _env('THROTTLE_DST_IP', ''))
    tc_bandwidth_max:    str   = field(default_factory=lambda: _env('TC_BANDWIDTH_MAX', '1000mbit'))
    tc_bandwidth_ratios: tuple = (0.3, 0.035)

    # ── Computation straggler simulation (CompSleepInjector) ──────────────────
    comp_inject_sleep:         bool  = field(default_factory=lambda: _env('COMP_INJECT_SLEEP',         True))
    comp_sleep_target_rank:    int   = field(default_factory=lambda: _env('COMP_SLEEP_TARGET_RANK',    -1))
    comp_sleep_prob_on:        float = field(default_factory=lambda: _env('COMP_SLEEP_PROB_ON',        0.20))
    comp_sleep_prob_off:       float = field(default_factory=lambda: _env('COMP_SLEEP_PROB_OFF',       0.20))
    comp_sleep_check_interval: int   = field(default_factory=lambda: _env('COMP_SLEEP_CHECK_INTERVAL', 10))
    comp_sleep_duration_ratio: float = field(default_factory=lambda: _env('COMP_SLEEP_DURATION_RATIO', 0.9))
    comp_sleep_seed:           int   = field(default_factory=lambda: _env('COMP_SLEEP_SEED',           43))

    # ── BERT / text models ────────────────────────────────────────────────────
    tokenizer_name:  str   = field(default_factory=lambda: _env('TOKENIZER_NAME',  'bert-base-uncased'))
    max_seq_length:  int   = field(default_factory=lambda: _env('MAX_SEQ_LENGTH',  384))
    grad_clip:       float = field(default_factory=lambda: _env('GRAD_CLIP',       1.0))
    warmup_ratio:    float = field(default_factory=lambda: _env('WARMUP_RATIO',    0.06))
    eval_interval:   int   = field(default_factory=lambda: _env('EVAL_INTERVAL',   5))

    # ── Computation detector (ComputationDetector) ────────────────────────────
    comp_window_size: int   = field(default_factory=lambda: _env('COMP_WINDOW_SIZE', 30))
    comp_n_min:       int   = field(default_factory=lambda: _env('COMP_N_MIN',       10))
    comp_k:           float = field(default_factory=lambda: _env('COMP_K',           2.5))
    comp_ewma_lambda: float = field(default_factory=lambda: _env('COMP_EWMA_LAMBDA', 0.1))

    # ── Logging / Results ─────────────────────────────────────────────────────
    log_interval: int = field(default_factory=lambda: _env('LOG_INTERVAL', 20))
    results_dir:  str = field(default_factory=lambda: _env('RESULTS_DIR',  './results'))
    resume:       Optional[str] = None
