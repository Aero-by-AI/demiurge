"""Which compiled Demiurge runs on this computer, how it is started and how it is told to stop an answer. The only file of the panel that knows the system."""
import ctypes, os, pathlib, platform, signal, subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
WINDOWS = os.name == "nt"

def flags():
    """What the processor can do, as Linux names it."""
    if not WINDOWS:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags"): return set(line.split(":")[1].split())
        return set()
    has = ctypes.windll.kernel32.IsProcessorFeaturePresent  # 40: AVX2, 41: AVX-512F. Windows does not tell of AVX-VNNI nor of the other parts of AVX-512: the engine is asked (try_out).
    return {n for n, k in (("avx2", 40), ("avx512f", 41)) if has(k)}

def builds():
    """The folders of engine/ worth trying here, the fastest first: amd uses AVX-512, intel AVX2 with AVX-VNNI, plain only AVX2."""
    system, f = "windows" if WINDOWS else "linux", flags()
    names = ["amd"] * ("avx512_vnni" in f or WINDOWS and "avx512f" in f) + ["intel"] * ("avx_vnni" in f or WINDOWS and "avx2" in f) + ["plain"] * ("avx2" in f)
    return [p for p in (ROOT / "engine" / f"{system}-{n}" for n in names) if p.is_dir()]

def command(folder):
    if WINDOWS: return [str(folder / "demiurge.exe")]
    own = folder / "lib" / "ld-linux-x86-64.so.2"  # Its own C library goes with it: it runs on any Linux of 64 bits.
    return [str(own), "--library-path", str(folder / "lib"), str(folder / "demiurge")] if own.exists() else [str(folder / "demiurge")]

def try_out(folder):
    """Without a model it only says how to use it; a processor that lacks something stops it first."""
    try: return b'"event"' in subprocess.run(command(folder), stdin=subprocess.DEVNULL, capture_output=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired): return False

def pick():
    if os.environ.get("ENGINE"): return [os.environ["ENGINE"]]
    for folder in builds():
        if try_out(folder): return command(folder)
    raise RuntimeError(f"there is no compiled Demiurge that runs on this computer ({platform.system()}, {platform.machine()}). It needs a processor with AVX2.")

def cores():
    """One thread per strong core, 16 at most."""
    count = os.cpu_count() or 4
    return max(2, min(16, count // 2 if count <= 12 else (count * 3) // 8 if "avx_vnni" in flags() and "avx512f" not in flags() else count // 2))

def start(engine, model, context, threads, cache):
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "GOMP_SPINCOUNT": "2000", "CACHE_GB": str(cache)}
    env.setdefault("LEARN_DIR", str(ROOT / "learned"))  # One folder for each model in it. LEARN_DIR= (empty) in the environment: nothing is learned.
    return subprocess.Popen([*engine, model, str(context)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env, cwd=ROOT)  # In ROOT: the files are told by short names, with no space in them.

def stop_answer(process):
    """The answer ends after the token being made."""
    if not WINDOWS: return process.send_signal(signal.SIGUSR1)
    k = ctypes.windll.kernel32; k.OpenEventW.restype = ctypes.c_void_p; event = k.OpenEventW(2, False, f"Local\\demiurge-stop-{process.pid}")  # The engine waits for it (port/posix.h).
    if event: k.SetEvent(ctypes.c_void_p(event)); k.CloseHandle(ctypes.c_void_p(event))

def close(process, writing=False, most=5):
    """Lets the engine finish what it is writing to the files (what it learned goes out after the answer), and only then ends it."""
    if process.poll() is not None: return
    try:
        if writing: stop_answer(process)
        process.stdin.close(); process.wait(most)  # With nothing more to be asked, it leaves by itself.
    except (OSError, ValueError, subprocess.TimeoutExpired): pass
    if process.poll() is None: process.kill()
    process.wait()
