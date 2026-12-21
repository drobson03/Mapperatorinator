import _pickle
import gc
import os
import time
import threading
import traceback
import torch
from multiprocessing.connection import Listener, Client

from mapperatorinator.inference.generation import model_generate, model_precompute_encoder
from mapperatorinator.model import Mapperatorinator
from mapperatorinator.tokenizer import Tokenizer


# The default address used for IPC
SOCKET_PATH = r'\\.\pipe\Mapperatorinator'


RETRY_SIGNAL = "RETRY_SIGNAL"

# generate_kwargs['op'] value that requests encoder precompute instead of generation
PRECOMPUTE_ENCODER_OP = "precompute_encoder"


if os.name == "nt":
    import msvcrt

    def portable_lock(fp):
        fp.seek(0)
        msvcrt.locking(fp.fileno(), msvcrt.LK_LOCK, 1)

    def portable_unlock(fp):
        fp.seek(0)
        msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def portable_lock(fp):
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)

    def portable_unlock(fp):
        fcntl.flock(fp.fileno(), fcntl.LOCK_UN)


class Locker:
    def __enter__(self):
        self.fp = open("./lockfile.lck", 'w+')
        portable_lock(self.fp)

    def __exit__(self, _type, value, tb):
        portable_unlock(self.fp)
        self.fp.close()


class InferenceServer:
    def __init__(
            self,
            model,
            tokenizer,
            max_batch_size=8,
            batch_timeout=0.2,
            idle_timeout=20,
            socket_path=SOCKET_PATH,
            fast_decoder_loop=False,
    ):
        """
        Initializes the inference server.
        :param model: The model to use for inference.
        :param tokenizer: The tokenizer to use for processing inputs.
        :param max_batch_size: Maximum batch size for processing requests.
        :param batch_timeout: Time in seconds to wait for more requests before processing a batch.
        :param idle_timeout: Time in seconds to wait before shutting down due to no clients.
        :param socket_path: The address used for IPC.
        :param fast_decoder_loop: Use the CUDA-graph fast decoder loop for batch-1
            requests with precomputed encoder outputs (see compiled_decode.py).
        """
        self.model: Mapperatorinator = model
        self.tokenizer: Tokenizer = tokenizer
        self.max_batch_size = max_batch_size
        self.batch_timeout = batch_timeout
        self.idle_timeout = idle_timeout
        self.socket_path = socket_path
        self.fast_decoder_loop = fast_decoder_loop
        self.grouped_requests = {}  # holds pending requests
        self.lock = threading.Lock()
        self.shutdown_flag = threading.Event()
        self.listener = None
        self.connections = 0
        self.request_event = threading.Event()  # set when a request is enqueued
        self.batch_thread = None

    def start(self):
        # Remove stale socket
        try:
            os.unlink(self.socket_path)
        except (FileNotFoundError, OSError):
            pass

        # Start IPC listener
        self.listener = Listener(self.socket_path)
        threading.Thread(target=self._listener_thread, daemon=True).start()
        # Start batcher thread
        self.batch_thread = threading.Thread(target=self._batch_thread, daemon=True)
        self.batch_thread.start()
        # Start idle monitor
        threading.Thread(target=self._idle_monitor, daemon=True).start()

    def stop(self):
        self.shutdown_flag.set()
        self.request_event.set()
        try:
            if self.listener is not None:
                self.listener.close()
        except Exception:
            pass
        try:
            os.unlink(self.socket_path)
        except Exception:
            pass

    def release_model(self):
        """Wait for inference to finish before releasing weights and CUDA graphs."""
        if self.batch_thread is not None:
            self.batch_thread.join()
        if self.fast_decoder_loop:
            from mapperatorinator.inference.compiled_decode import clear_decoder_cache
            clear_decoder_cache(self.model)
        self.model = None
        self.tokenizer = None
        self.grouped_requests.clear()

    def _listener_thread(self):
        while not self.shutdown_flag.is_set():
            try:
                conn = self.listener.accept()
                # Handle each client in its own thread
                threading.Thread(target=self._client_handler, args=(conn,), daemon=True).start()
            except (OSError, EOFError) as e:
                print(f"[Listener] Error in accept: {e}")
                time.sleep(1)  # Wait before retrying

    def _client_handler(self, conn):
        with self.lock:
            self.connections += 1
        try:
            with conn:
                while True:
                    try:
                        model_kwargs, generate_kwargs = conn.recv()
                    except _pickle.UnpicklingError:
                        print("UnpicklingError detected! Requesting a retry from the client.")
                        # Tell the client to try again
                        conn.send(RETRY_SIGNAL)
                        # Loop back to conn.recv() to wait for the resent data
                        continue
                    except (EOFError, OSError):
                        break

                    # Group by generate_kwargs AND input kind: requests carrying
                    # precomputed encoder outputs cannot be collated with requests
                    # carrying raw audio (different tensor keys).
                    generate_kwargs_set = (frozenset(generate_kwargs.items()), 'encoder_outputs' in model_kwargs)

                    # Prepare a response event
                    response_event = threading.Event()
                    inputs = model_kwargs.get('inputs')
                    batch_size = inputs.shape[0] if inputs is not None else model_kwargs['encoder_outputs'].shape[0]
                    record = {
                        'model_kwargs': model_kwargs,
                        'total_work': batch_size,
                        'work_done': 0,
                        'conn': conn,
                        'event': response_event,
                        'result': None,
                        'generated_tokens': 0,
                        'elapsed_seconds': 0.0,
                    }

                    # Enqueue request
                    with self.lock:
                        if generate_kwargs_set in self.grouped_requests:
                            self.grouped_requests[generate_kwargs_set].append(record)
                        else:
                            self.grouped_requests[generate_kwargs_set] = [record]
                        self.request_event.set()

                    # Wait until batch thread processes it
                    response_event.wait()

                    # Send back result
                    try:
                        conn.send(record['result'])
                    except BrokenPipeError:
                        # Client disconnected
                        break
        finally:  # Ensure we always close the connection
            with self.lock:
                self.connections -= 1

    def _batch_thread(self):
        while not self.shutdown_flag.is_set():
            # Wake as soon as a request is enqueued instead of polling on a fixed
            # sleep (which taxed every request of a sequential client with up to
            # batch_timeout of latency).
            self.request_event.wait(timeout=self.batch_timeout)
            if self.shutdown_flag.is_set():
                break
            with self.lock:
                if not self.grouped_requests:
                    # Enqueue + set happen under this lock, so clearing here
                    # cannot drop a wakeup.
                    self.request_event.clear()
                    continue
                gather = self.connections > 1
            if gather:
                # Multiple clients are connected: wait a gather window so their
                # concurrent requests can merge into one batch. A single client
                # is necessarily sequential, so gathering would only add latency.
                time.sleep(self.batch_timeout)
            with self.lock:
                if not self.grouped_requests:
                    continue
                generate_kwargs_set = list(self.grouped_requests.keys())[0]
                requests: list = self.grouped_requests[generate_kwargs_set]

                generate_kwargs: dict = dict(generate_kwargs_set[0])
                cfg_scale = generate_kwargs.get('cfg_scale', 1.0)
                num_beams = generate_kwargs.get('num_beams', 1)
                batch_multiplier = 2 * num_beams if cfg_scale > 1 else num_beams

                # Grab full or partial requests until BATCH_SIZE is reached or requests is empty
                batch_requests = []
                remaining_batch_size = self.max_batch_size // batch_multiplier
                while remaining_batch_size > 0 and len(requests) > 0:
                    request = requests.pop(0)
                    req_kwargs = request['model_kwargs']
                    req_total_work = request['total_work']
                    req_work_done = request['work_done']
                    req_remaining_work = req_total_work - req_work_done
                    work = min(req_remaining_work, remaining_batch_size)
                    batch_requests.append((self._cut_model_kwargs(req_kwargs, req_work_done, work), request, work))
                    remaining_batch_size -= work
                    if req_remaining_work > work:
                        # If there is still work left, re-add the record to the queue
                        requests.insert(0, request)

                if not self.grouped_requests[generate_kwargs_set]:
                    del self.grouped_requests[generate_kwargs_set]

            try:
                # Collate inputs
                keys = [k for k in batch_requests[0][0].keys() if batch_requests[0][0][k] is not None]
                model_kwargs = {}
                paddings = [0 for _ in range(len(batch_requests))]  # For padding left
                for k in keys:
                    kwargses = [b[0][k] for b in batch_requests]
                    # Pad left if necessary
                    if kwargses[0].dim() > 1:
                        max_len = max(tensor.size(-1) for tensor in kwargses)
                        if k == 'decoder_input_ids':
                            paddings = [max_len - tensor.size(-1) for tensor in kwargses]
                        kwargses = [torch.nn.functional.pad(tensor, (max_len - tensor.size(-1), 0)) for tensor in kwargses]
                    model_kwargs[k] = torch.cat(kwargses, dim=0)

                op = generate_kwargs.pop('op', None)
                if op == PRECOMPUTE_ENCODER_OP:
                    outputs, stats = model_precompute_encoder(
                        self.model, model_kwargs, audio_path=generate_kwargs.get('audio_path')
                    )
                else:
                    outputs, stats = self._model_generate(model_kwargs, generate_kwargs)
                generated_tokens_per_sample = stats.get('generated_tokens_per_sample', [])

                # Split and dispatch results
                batch_i = 0
                for i, (_, request, work_done) in enumerate(batch_requests):
                    padding = paddings[i]
                    out = outputs[batch_i:batch_i + work_done, padding:]  # Remove padding from the left
                    request_generated_tokens = sum(generated_tokens_per_sample[batch_i:batch_i + work_done])
                    batch_i += work_done
                    request['result'] = out if request['result'] is None else torch.cat((request['result'], out), dim=0)
                    request['work_done'] += work_done
                    request['generated_tokens'] += request_generated_tokens
                    request['elapsed_seconds'] += stats.get('elapsed_seconds', 0.0)
                    if request['work_done'] >= request['total_work']:
                        # All work done for this record, signal completion
                        elapsed_seconds = request['elapsed_seconds']
                        generated_tokens = request['generated_tokens']
                        request['result'] = {
                            'output': request['result'],
                            'stats': {
                                'generated_tokens': generated_tokens,
                                'elapsed_seconds': elapsed_seconds,
                                'tokens_per_second': generated_tokens / elapsed_seconds if elapsed_seconds > 0 else 0.0,
                            },
                        }
                        request['event'].set()
            except Exception as e:
                print(f"[Batch Thread] Error processing batch: {e}")
                traceback.print_exc()
                # Signal all requests in this batch to retry
                for _, request, _ in batch_requests:
                    request['result'] = RETRY_SIGNAL
                    request['event'].set()  # Signal completion
            finally:
                torch.cuda.empty_cache()  # Clear any cached memory, otherwise will definitely run out of memory if multiple batch sizes are used

    def _model_generate(self, model_kwargs, generate_kwargs):
        # Batch-1 requests with precomputed encoder outputs go through the fast
        # decoder loop when enabled; merged batches and beam search use the stock
        # generate (the fast loop is captured for a fixed batch size and stops on
        # the first EOS, which is wrong for independent batched sequences).
        if (self.fast_decoder_loop
                and isinstance(model_kwargs.get('encoder_outputs'), torch.Tensor)
                and model_kwargs['encoder_outputs'].shape[0] == 1
                and generate_kwargs.get('num_beams', 1) == 1):
            from mapperatorinator.inference.compiled_decode import model_generate_compiled
            return model_generate_compiled(self.model, self.tokenizer, model_kwargs, generate_kwargs)
        return model_generate(self.model, self.tokenizer, model_kwargs, generate_kwargs)

    def _cut_model_kwargs(self, model_kwargs, start, length):
        """Cuts the model_kwargs tensors to the specified range."""
        return {k: v[start:start + length] if isinstance(v, torch.Tensor) else v for k, v in model_kwargs.items()}

    def _idle_monitor(self):
        last_activity = time.time()
        while not self.shutdown_flag.is_set():
            if self.shutdown_flag.wait(self.idle_timeout / 2):
                return
            with self.lock:
                if self.connections > 0:
                    last_activity = time.time()
            if time.time() - last_activity > self.idle_timeout:
                # No requests for a while: shutdown
                self.stop()


class InferenceClient:
    def __init__(
            self,
            model_loader,
            tokenizer_loader,
            max_batch_size=8,
            batch_timeout=0.2,
            idle_timeout=20,
            server_thread_daemon=False,
            socket_path=SOCKET_PATH,
            fast_decoder_loop=False,
    ):
        """
        Initializes the inference client. Automatically starts the inference server if it is not running.
        :param model_loader: Function to load the model.
        :param tokenizer_loader: Function to load the tokenizer.
        :param max_batch_size: Maximum batch size for processing requests.
        :param batch_timeout: Time in seconds to wait for more requests before processing a batch.
        :param idle_timeout: Time in seconds to wait before shutting down due to no clients.
        :param server_thread_daemon: Whether the auto-started background server thread should be daemonized.
        :param socket_path: The address used for IPC.
        :param fast_decoder_loop: Enable the CUDA-graph fast decoder loop on the auto-started server.
        """
        self.model_loader = model_loader
        self.tokenizer_loader = tokenizer_loader
        self.max_batch_size = max_batch_size
        self.batch_timeout = batch_timeout
        self.idle_timeout = idle_timeout
        self.server_thread_daemon = server_thread_daemon
        self.socket_path = socket_path
        self.fast_decoder_loop = fast_decoder_loop
        self.conn = None
        self.last_generation_stats = None
        self._server = None
        self._server_thread = None
        self._server_ready = threading.Event()
        self._server_error = None
        torch.multiprocessing.set_sharing_strategy("file_system")

    def __enter__(self):
        self._reconnect()
        return self

    def _reconnect(self):
        with Locker():
            try:
                self.conn = Client(self.socket_path)
            except FileNotFoundError:
                # No server: start one
                self._start_server_thread()
                self._wait_for_server_start()
                self.conn = Client(self.socket_path)

    def _start_server_thread(self):
        if self._server_thread is not None and self._server_thread.is_alive():
            if not self._server_ready.is_set():
                return
            if self._server is not None and not self._server.shutdown_flag.is_set():
                return
            # An idle server may still be releasing its model after closing IPC.
            self._server_thread.join()

        self._server_ready.clear()
        self._server_error = None
        self._server_thread = threading.Thread(
            target=self._start_server,
            args=(self.model_loader, self.tokenizer_loader),
            daemon=self.server_thread_daemon,
        )
        self._server_thread.start()

    def __exit__(self, exception_type, exception_value, exception_traceback):
        if self.conn:
            self.conn.close()

    def _start_server(self, model_loader, tokenizer_loader):
        server = None
        model = tokenizer = None
        try:
            model = model_loader()
            tokenizer = tokenizer_loader()
            server = InferenceServer(
                model,
                tokenizer,
                max_batch_size=self.max_batch_size,
                batch_timeout=self.batch_timeout,
                idle_timeout=self.idle_timeout,
                socket_path=self.socket_path,
                fast_decoder_loop=self.fast_decoder_loop,
            )
            self._server = server
            server.start()
            self._server_ready.set()
            server.shutdown_flag.wait()
        except Exception as exc:
            # Do not retain a traceback containing the model or failed allocations.
            self._server_error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                if server is not None:
                    server.stop()
                    server.release_model()
            finally:
                self._server = None
                model = tokenizer = server = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._server_ready.set()

    def _wait_for_server_start(self):
        self._server_ready.wait()
        if self._server_error is not None:
            raise RuntimeError(f"Failed to start inference server: {self._server_error}")

    def generate(self, model_kwargs, generate_kwargs, max_retries=3):
        attempts = 0
        while attempts < max_retries:
            # Send request and wait for response
            try:
                self.conn.send((model_kwargs, generate_kwargs))
                result = self.conn.recv()
            except (EOFError, OSError):
                print("Connection error, attempting to reconnect...")
                self._reconnect()
                attempts += 1
                continue

            if result == RETRY_SIGNAL:
                print("Retrying request due to Error.")
                attempts += 1
                continue
            else:
                if isinstance(result, dict) and 'output' in result:
                    self.last_generation_stats = result.get('stats')
                    return result['output']
                self.last_generation_stats = None
                return result

        raise RuntimeError(f"Failed to get a valid response after {max_retries} attempts.")

    def precompute_encoder(self, model_kwargs, *, audio_path=None):
        """Precompute encoder outputs for N windows on the server.

        model_kwargs must hold 'inputs' (N, L_raw) plus optional 'diff_params' / 'frame_times_ms'.
        Returns an (N, L_enc, D) CPU tensor to pass
        per window as model_kwargs['encoder_outputs'] in generate requests.
        """
        gen_kwargs = {'op': PRECOMPUTE_ENCODER_OP}
        if audio_path is not None:
            gen_kwargs['audio_path'] = audio_path
        return self.generate(model_kwargs, gen_kwargs)

    def ensure_server(self):
        """Ensure the background inference server is running.

        This is useful when an external owner (e.g., a web UI) wants to start the
        server once and keep it alive independently of any per-job client
        connections.
        """
        with Locker():
            if not os.path.exists(self.socket_path):
                self._start_server_thread()
                # Keep startup serialized until the listener is ready.
                self._wait_for_server_start()

    def shutdown_server(self, join_timeout=5.0):
        if self.conn:
            try:
                self.conn.close()
            except Exception:
                pass
            finally:
                self.conn = None

        server_thread = self._server_thread
        if server_thread is not None and server_thread.is_alive() and self._server is None:
            self._server_ready.wait()
        if self._server is not None:
            self._server.stop()
        if server_thread is not None and server_thread.is_alive():
            server_thread.join(timeout=join_timeout)
            if server_thread.is_alive():
                raise RuntimeError("Inference server is still shutting down")
