import argparse
import contextlib
import os
import shlex
import shutil
import traceback
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, cast

from datasets import load_dataset
from docker import DockerClient, from_env
from docker.errors import APIError, ImageNotFound, NotFound
from docker.models.containers import Container, ExecResult
from tqdm import tqdm

AGENT_IMAGE = "pywen/agent:0.1"
AGENT_IMAGE_DOCKERFILE = "Dockerfile.pywen-agent"

AGENT_IMAGE_PATH_IN_CONTAINER = "/opt/Pywen"
UV_BIN_IN_CONTAINER = "/root/.local/bin/uv"
UV_SHARE_IN_CONTAINER = "/root/.local/share/uv"

HOST_AGENT_CACHE_DIRNAME = "pywen_agent_cache"
HOST_UV_BIN_DIRNAME = "uv_bin"
HOST_UV_SHARE_DIRNAME = "uv_share"
RESULTS_DIRNAME = "results"


class DockerOps:
    """ docker 操作的统一封装,增加错误处理机制 """

    # 国内可用的 Docker Hub 镜像代理（支持动态转发拉取，即使未缓存的镜像也可拉取）
    # 仅在 ghcr.io / Docker Hub 都失败时作为兜底方案
    DOCKER_MIRRORS = [
        "docker.m.daocloud.io",
        "docker.xuanyuan.me",
        "hub.rat.dev",
        "docker.1ms.run",
    ]

    def __init__(self):
        self.client: DockerClient = from_env()

    def image_exists(self, name: str) -> bool:
        try:
            self.client.images.get(name)
            return True
        except ImageNotFound:
            return False

    # 连续重试次数达到此阈值即主动放弃，切换到下一个源
    MAX_CONSECUTIVE_RETRIES = 10

    def _stream_pull(self, full_repo_tag: str, label: str) -> None:
        """
        通过 Docker SDK 流式拉取镜像，边拉边打印状态，并检测错误。

        增强特性：
        - 显示层 ID 前 8 位，便于区分多层的并行进度
        - 追踪整体进度（已完成层数 / 总层数）
        - 检测连续 Retrying，超过 MAX_CONSECUTIVE_RETRIES 次主动放弃

        full_repo_tag: 完整的镜像名（含 registry/repo:tag），如 "ghcr.io/epoch-research/abc:latest"
        label: 日志中显示的名称（如 "ghcr.io" 或 "docker.m.daocloud.io"）
        """
        repo_part, _, tag_part = full_repo_tag.rpartition(":")
        if not tag_part:
            raise ValueError(f"Missing tag in {full_repo_tag}")

        # 追踪每层状态：layer_id -> last printed line
        layer_lines: dict = {}
        total_layers: set = set()
        completed_layers: set = set()
        consecutive_retries = 0
        last_print_overall = 0  # 上次打印整体进度时的 completed 数

        for chunk in self.client.api.pull(repo_part, tag=tag_part, stream=True, decode=True):
            if not isinstance(chunk, dict):
                continue

            # 1. 错误立即抛出
            if "error" in chunk:
                raise RuntimeError(f"Pull error from {label}: {chunk['error']}")

            if "status" not in chunk:
                continue

            status = chunk["status"]
            layer_id = chunk.get("id", "")
            short_id = layer_id[:8] if layer_id else "-"
            progress = chunk.get("progress", "")

            # 2. 统计层数与完成数
            if layer_id:
                total_layers.add(layer_id)
                if status in ("Pull complete", "Already exists", "Download complete"):
                    completed_layers.add(layer_id)

            # 3. 连续 Retrying 计数
            if "Retrying" in status:
                consecutive_retries += 1
                if consecutive_retries >= self.MAX_CONSECUTIVE_RETRIES:
                    raise RuntimeError(
                        f"Aborting {label} pull after {consecutive_retries} consecutive retries "
                        f"(network unstable)"
                    )
            elif status not in ("Waiting",):
                # 任何实质进展（Downloading / Download complete / Pull complete 等）都重置计数
                consecutive_retries = 0

            # 4. 打印层级别进度（只在该层状态变化时打印）
            line = f"   [{label}] [{short_id}] {status}{' ' + progress if progress else ''}"
            prev = layer_lines.get(layer_id)
            if prev != line:
                # 当 progress 字段频繁变化时，仅在 status 变化或每 5 次更新时打印，避免刷屏
                # 同一 status 下 progress 不断更新时，每 5 次刷新一次
                if prev is None or prev.split("] [")[1].split("]")[0] != line.split("] [")[1].split("]")[0]:
                    # status 字段变化，总是打印
                    print(line)
                    layer_lines[layer_id] = line
                else:
                    # 同一 status 下，progress 更新限频
                    # 简单策略：每 5 次实际变化只打印一次
                    counter_key = f"_counter_{layer_id}"
                    layer_lines[counter_key] = layer_lines.get(counter_key, 0) + 1
                    if layer_lines[counter_key] % 5 == 0:
                        print(line)
                        layer_lines[layer_id] = line

            # 5. 每当有新层完成，打印整体进度
            if len(completed_layers) > last_print_overall:
                last_print_overall = len(completed_layers)
                total = len(total_layers) if total_layers else "?"
                print(f"   [{label}] 整体进度: {last_print_overall}/{total} 层完成")

    def pull_image(self, name: str, fallback_name: Optional[str] = None) -> None:
        """
        拉取 Docker 镜像。

        策略：
        0. 先检查 name 是否已存在于本地 → 直接返回（避免重复拉取，这点很关键）
        1. 再检查 fallback_name 是否已存在于本地，存在则直接 retag
        2. 如果 name 含第三方 registry 前缀（如 ghcr.io），优先从该 registry 拉取
        3. 若失败且有 fallback_name（Docker Hub 名），尝试从 Docker Hub 拉取
        4. 再失败则通过国内镜像代理（镜像源前缀拼接在 repo 前，不使用不存在的 registry 参数）
        5. 任何路径成功后，都务必用 image_exists() 真实验证
        """
        last_err = None
        is_third_party = "/" in name and name.split("/")[0] not in ("swebench", "library", None)

        # 0. 最优先：目标镜像已存在于本地，直接返回
        if self.image_exists(name):
            print(f"   ✅ 本地缓存命中: {name}")
            return

        # 1. fallback_name（Docker Hub 名）已存在于本地 → 直接 retag
        if fallback_name and self.image_exists(fallback_name):
            img = self.client.images.get(fallback_name)
            img.tag(name)
            print(f"   ✅ 本地已有 {fallback_name}，已 tag 为: {name}")
            return

        # 2. 主路径：从第三方 registry（ghcr.io 等）拉取
        if is_third_party:
            try:
                registry = name.split("/")[0]
                print(f"   从 {registry} 拉取: {name}")
                self._stream_pull(name, label=registry)
                if self.image_exists(name):
                    print(f"   ✅ 拉取成功: {name}")
                    return
                raise RuntimeError("Stream completed but image not found locally")
            except Exception as e:
                last_err = e
                print(f"   ⚠️  {registry} 拉取失败: {e}")
                if not fallback_name:
                    raise RuntimeError(f"Failed to pull {name} from {registry}: {e}")
                print(f"   尝试 Docker Hub fallback: {fallback_name}")
                dh_name = fallback_name
                need_tag_back = True
        else:
            dh_name = name
            need_tag_back = False

        # 3. Fallback: 从 Docker Hub 拉取
        try:
            self.client.images.pull(dh_name)
            if need_tag_back:
                self.client.images.get(dh_name).tag(name)
            if self.image_exists(name):
                print(f"   ✅ Docker Hub fallback 成功: {name}")
                return
            raise RuntimeError("Docker Hub pull completed but image not found")
        except Exception as e:
            last_err = e

        # 4. 国内镜像代理动态转发（作为最后兜底）
        #    注意：Docker SDK 不支持 registry 参数，必须把镜像源前缀拼到 repo 字符串前
        for mirror in self.DOCKER_MIRRORS:
            try:
                repo, _, tag = dh_name.rpartition(":")
                tag = tag or "latest"

                # 正确的做法：把镜像源前缀拼在 repo 前，组成完整 repo 名
                mirrored_repo_tag = f"{mirror}/{repo}:{tag}"

                print(f"   Docker Hub 直连失败，尝试镜像源 {mirror} ...")
                self._stream_pull(mirrored_repo_tag, label=mirror)

                if not self.image_exists(mirrored_repo_tag):
                    raise RuntimeError("Mirror pull completed but image not found")

                img = self.client.images.get(mirrored_repo_tag)
                img.tag(dh_name)
                if need_tag_back:
                    img.tag(name)

                if self.image_exists(name):
                    print(f"   ✅ 镜像 {name} 拉取成功（通过 {mirror}）")
                    return
                raise RuntimeError("Retag succeeded but target name missing")
            except Exception as e:
                last_err = e
                print(f"   ⚠️  镜像源 {mirror} 失败: {e}")
                continue

        raise RuntimeError(
            f"Failed to pull image {name}: {last_err}\n"
            f"Tried Epoch AI (ghcr.io) + Docker Hub + mirrors: {self.DOCKER_MIRRORS}"
        )

    def build_image(self, tag: str, dockerfile: Path, context: Path) -> None:
        try:
            stream = self.client.api.build(
                path=str(context),
                dockerfile=str(dockerfile.name),
                tag=tag,
                decode=True,
                rm=True
            )
            for chunk in stream:
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
        except APIError as e:
            raise RuntimeError(f"Docker build failed: {e}") from e

    def run_container(self, image: str, *, command: str = "/bin/bash", detach: bool = True,
                      tty: bool = False, stdin_open: bool = True, environment: dict | None = None,
                      volumes: dict | None = None, working_dir: str | None = None) -> Container:
        try:
            container = self.client.containers.run(
                image=image,
                command=command,
                detach=detach,
                tty=tty,
                stdin_open=stdin_open,
                environment=environment or {},
                volumes=volumes or {},
                working_dir=working_dir
            )
            return cast(Container, container)
        except Exception as e:
            raise RuntimeError(f"Failed to run container from {image}: {e}") from e

    def exec_sh(self, container: Container, shell_cmd: str, check: bool = True) -> str:
        """ 在容器内用 /bin/bash -lc 执行命令。统一解析 ExitCode 和输出，失败时抛错。 """
        try:
            res: ExecResult = container.exec_run(
                    cmd=["/bin/bash", "--noprofile", "--norc", "-lc", shell_cmd],
                    tty=False,
                    stdin=False,
            )
        except Exception as e:
            raise RuntimeError(f"Exec failed: {shell_cmd}\n{e}") from e

        code = getattr(res, "exit_code", None)
        out = getattr(res, "output", None)
        if code is None:
            code = res[0]
            out = res[1]
        text = out.decode("utf-8", "ignore") if isinstance(out, (bytes, bytearray)) else (out or "")

        if check and code != 0:
            raise RuntimeError(f"Command failed ({code}): {shell_cmd}\n{text}")
        return text

    def stop_and_remove(self, container: Container | None) -> None:
        if container is None:
            return
        with contextlib.suppress(Exception):
            container.stop(timeout=5)
        with contextlib.suppress(Exception):
            container.remove()

    def cp_from_container(self, container: Container, src_path: str, dst: Path) -> None:
        """ 将容器内路径内容复制到宿主目录。dst 若不存在会创建。 """
        dst.mkdir(parents=True, exist_ok=True)
        try:
            stream, _ = container.get_archive(src_path)
        except NotFound as e:
            raise RuntimeError(f"Path not found in container: {src_path}") from e
        import io as _io
        import tarfile
        bio = _io.BytesIO()
        for chunk in stream:
            bio.write(chunk)
        bio.seek(0)
        with tarfile.open(fileobj=bio, mode="r|*") as tar:
            # 缓存目录最终会以只读方式挂载回 Linux 容器作为 /opt/Pywen 使用，
            # 因此所有符号链接（包括 venv 的绝对链接 bin/python → /root/.local/share/uv/.../python3.12）
            # 必须原样保留，挂载回容器后才能正确解析。
            #
            # filter="fully_trusted"：不做任何安全过滤，保留所有原链接（含绝对链接）。
            #   - 绝对链接不会被拒绝（避免 data_filter 的 AbsoluteLinkError）
            #   - 同时满足 Python 3.14 强制 filter 参数的要求
            #
            # 逐个提取并跳过 [Errno 62] Too many levels of symbolic links：
            #   - 个别 terminfo 等深层相对链接 macOS 文件系统无法创建
            #   - 这些是 ncurses 终端库条目，pywen 运行不依赖，可安全跳过
            for member in tar:
                try:
                    tar.extract(member, path=dst, filter="fully_trusted")
                except TypeError:
                    # Python < 3.12 无 filter 参数，退回原行为
                    try:
                        tar.extract(member, path=dst)
                    except OSError as e:
                        if e.errno != 62:
                            raise
                except OSError as e:
                    if e.errno != 62:
                        raise

@dataclass
class BenchmarkConfig:
    valid_datasets: list[str]
    load_dataset: Callable[[str], Any]
    image_name: Callable[[str], str]          # 镜像全名（用于 pull / run，Epoch AI 或 Docker Hub）
    image_name_dockerhub: Callable[[str], str] # 仅 Docker Hub 原始命名（fallback 用）
    problem_statement: Callable[[dict, Path], Any]
    working_dir: Callable[[str], str]
    evaluate_harness: Callable[..., list[str]]
    evaluate_harness_before: Callable[..., Any]
    evaluate_harness_after: Callable[..., Any]

def _write_problem_statement(instance_dir: Path, content: str) -> int:
    with open(instance_dir / "problem_statement.txt", "w", encoding="utf-8") as f:
        return f.write(content)

BENCHMARK_CONFIG: dict[str, BenchmarkConfig] = {
    "SWE-bench": BenchmarkConfig(
        valid_datasets=["SWE-bench", "SWE-bench_Lite", "SWE-bench_Verified"],
        load_dataset=lambda dataset_name: load_dataset(f"princeton-nlp/{dataset_name}", split="test"),
        # Epoch AI 在 ghcr.io 上维护的公共镜像仓库（2290/2294 = 99.8% 覆盖率，大小仅 67GB）
        image_name=lambda instance_id: f"ghcr.io/epoch-research/swe-bench.eval.x86_64.{instance_id.lower()}:latest",
        # Docker Hub 原始命名（Epoch AI 上没有时的 fallback，同时用于本地缓存匹配）
        image_name_dockerhub=lambda instance_id: f"swebench/sweb.eval.x86_64.{instance_id.lower().replace('__', '_1776_')}:latest",
        problem_statement=lambda instance, instance_dir: _write_problem_statement(instance_dir, instance.get("problem_statement", "")),
        working_dir=lambda instance_id: "/testbed/",
        evaluate_harness=lambda dataset_name, task_results_dir, task_id, max_workers: [
            "swebench_venv/bin/python",
            "-m", "swebench.harness.run_evaluation",
            "--dataset_name", f"princeton-nlp/{dataset_name}",
            "--predictions_path", (task_results_dir / "predictions.json").absolute().as_posix(),
            "--max_workers", str(max_workers),
            "--run_id", task_id,
        ],
        evaluate_harness_before=lambda: None,
        evaluate_harness_after=lambda: None,
    ),
}

class BenchmarkEvaluation:
    def __init__(self, benchmark: str, working_dir: str, config_path: str, dataset_name: str = "SWE-bench_Lite",
        run_id: str = "pywen-agent",  max_workers: int = 4, instance_ids: list[str] | None = None,
        agent_name: str = "pywen", pattern: str | None = None, limit: int | None = None,
        force: bool = False):

        self.pattern = pattern
        self.limit   = limit
        self.skip_completed = not force  # 默认跳过已完成的，--force 时重跑所有
        self.ops = DockerOps()

        self.benchmark = benchmark
        self.config = BENCHMARK_CONFIG[benchmark]
        self.dataset_name = dataset_name
        self.dataset = self.config.load_dataset(self.dataset_name)

        eval_dir = Path(__file__).parent.resolve()
        self.working_dir = (eval_dir / working_dir).resolve()
        self.working_dir.mkdir(parents=True, exist_ok=True)

        self.config_src = self._resolve_config_path(Path(config_path))
        self.config_dest = self.working_dir / f"pywen_config{self.config_src.suffix}"
        shutil.copy(self.config_src, self.config_dest)

        self.results_dir = (eval_dir / RESULTS_DIRNAME).resolve()
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.task_id = f"{benchmark}_{dataset_name}_{run_id}".replace("/", "_")
        self.task_results_dir = self.results_dir / self.task_id
        self.task_results_dir.mkdir(parents=True, exist_ok=True)

        # 单实例运行超时（秒）。防止 LLM 调用卡死或 pywen 无输出时整体卡住
        self.instance_timeout_seconds = int(os.environ.get("PYWEN_EVAL_INSTANCE_TIMEOUT", 60 * 30))

        if instance_ids is not None:
            self.instance_ids = instance_ids
        else:
            ids = [item["instance_id"] for item in self.dataset]
            if hasattr(self, "pattern") and self.pattern:
                import re
                regex = re.compile(self.pattern)
                ids = [iid for iid in ids if regex.search(iid)]
            if hasattr(self, "limit") and self.limit:
                ids = ids[: self.limit]

            self.instance_ids = ids

        self.max_workers = max_workers
        self.agent_name = agent_name

        self.host_agent_cache = self.working_dir / HOST_AGENT_CACHE_DIRNAME
        self.host_agent_cache.mkdir(parents=True, exist_ok=True)

    def _resolve_config_path(self, user_path: Path) -> Path:
        if user_path and user_path.exists():
            return user_path
    
        home_default = Path.home() / ".pywen" / "pywen_config.yaml"
        if home_default.exists():
            return home_default
    
        repo_root = Path(__file__).parents[2].resolve()
        example = repo_root / "pywen_config.example.yaml"
        if example.exists():
            return example
    
        raise FileNotFoundError(
            "No YAML config found. Expected one of: "
            f"{user_path} (from --config) OR {home_default} OR {example}"
        )

    def ensure_agent_image_and_cache(self):
        repo_root = Path(__file__).parents[2].resolve()
        dockerfile = repo_root / AGENT_IMAGE_DOCKERFILE
        if not dockerfile.exists():
            raise FileNotFoundError(f"Missing {AGENT_IMAGE_DOCKERFILE} at repo root: {dockerfile}")

        if not self.ops.image_exists(AGENT_IMAGE):
            print(f"Building agent image {AGENT_IMAGE} ...")
            self.ops.build_image(tag=AGENT_IMAGE, dockerfile=dockerfile, context=repo_root)
        else:
            print(f"Found agent image {AGENT_IMAGE}")

        target_pywen = self.host_agent_cache / "Pywen"
        target_uv_bin = self.host_agent_cache / HOST_UV_BIN_DIRNAME
        target_uv_share = self.host_agent_cache / HOST_UV_SHARE_DIRNAME

        need_export = not (target_pywen.exists() and (target_uv_bin / "uv").exists() and (target_uv_share / "uv").exists())
        if need_export:
            print("Exporting agent cache from image ...")
            container = None
            try:
                container = self.ops.run_container(AGENT_IMAGE, command="sleep 60")

                shutil.rmtree(target_pywen, ignore_errors=True)
                shutil.rmtree(target_uv_bin, ignore_errors=True)
                shutil.rmtree(target_uv_share, ignore_errors=True)

                # /opt/Pywen -> host
                self.ops.cp_from_container(container, AGENT_IMAGE_PATH_IN_CONTAINER, self.host_agent_cache)

                # /root/.local/bin/uv -> host/uv_bin/uv
                target_uv_bin.mkdir(parents=True, exist_ok=True)
                self.ops.cp_from_container(container, UV_BIN_IN_CONTAINER, target_uv_bin)

                # /root/.local/share/uv -> host/uv_share/uv
                target_uv_share.mkdir(parents=True, exist_ok=True)
                self.ops.cp_from_container(container, UV_SHARE_IN_CONTAINER, target_uv_share)

                resolved = self.ops.exec_sh(
                    container, "readlink -f /opt/Pywen/.venv/bin/python || true", check=False
                ).strip()
                print(f"venv python resolves to: {resolved or 'EMPTY'}")
            finally:
                self.ops.stop_and_remove(container)
        else:
            print("Found existing host cache of pywen-agent. Skipping export.")

    
    def pull_images(self):
        # 构建拉取映射：Epoch AI 名为 key，Docker Hub 名为 fallback
        tasks = {}
        for iid in self.instance_ids:
            epoch_name = self.config.image_name(iid)
            dh_name = self.config.image_name_dockerhub(iid)
            if epoch_name not in tasks:
                tasks[epoch_name] = dh_name  # fallback: Docker Hub 名

        print(f"Preparing {len(tasks)} SWE images ...")
        for epoch_name, dh_name in tqdm(tasks.items(), desc="Pull SWE images"):
            if not self.ops.image_exists(epoch_name):
                self.ops.pull_image(epoch_name, fallback_name=dh_name)

    def _is_instance_completed(self, instance_id: str) -> bool:
        """检查实例是否已真正完成。

        判定规则（更严格，避免误判为已完成而跳过）：
        - patch 文件存在且非空  → 已完成
        - 否则一律视为未完成（log 非空只能说明跑过，不能代表已完成，很可能是失败了，允许重跑）
        """
        instance_res_dir = self.task_results_dir / instance_id
        patch_path = instance_res_dir / f"{instance_id}.patch"
        if patch_path.exists() and patch_path.stat().st_size > 0:
            return True
        return False

    def run_one_instance(self, instance_id: str):
        # Skip if already completed
        if self.skip_completed and self._is_instance_completed(instance_id):
            print(f"⏭️  Skipping {instance_id} (already completed)")
            return
        
        ops = DockerOps()
        instance = next((i for i in self.dataset if i["instance_id"] == instance_id), None)
        if not instance:
            print(f"Instance {instance_id} not found")
            return
    
        image_name = self.config.image_name(instance_id)
        image_dh_name = self.config.image_name_dockerhub(instance_id)
        if not ops.image_exists(image_name):
            print(f"Pulling {image_name} ...")
            ops.pull_image(image_name, fallback_name=image_dh_name)
    
        instance_res_dir = self.task_results_dir / instance_id
        instance_res_dir.mkdir(parents=True, exist_ok=True)
        self.config.problem_statement(instance, instance_res_dir)
    
        host_pywen = (self.host_agent_cache / "Pywen").resolve()
        host_uv_bin = (self.host_agent_cache / HOST_UV_BIN_DIRNAME).resolve()
        host_uv_share = (self.host_agent_cache / HOST_UV_SHARE_DIRNAME).resolve()
    
        volumes = {
            str(instance_res_dir): {"bind": "/results", "mode": "rw"},
            str(host_pywen): {"bind": AGENT_IMAGE_PATH_IN_CONTAINER, "mode": "ro"},
            str(host_uv_bin): {"bind": "/root/.local/bin", "mode": "ro"},
            str(host_uv_share): {"bind": "/root/.local/share", "mode": "ro"},
        }
        environment = {
            "PATH": "/root/.local/bin:" + os.environ.get("PATH", ""),
        }
    
        container = None
        try:
            container = ops.run_container(
                image=image_name,
                command="/bin/bash",
                environment=environment,
                volumes=volumes,
                tty=True,
                stdin_open=True,
            )
    
            verify = ops.exec_sh(
                container,
                f'[ -x "{AGENT_IMAGE_PATH_IN_CONTAINER}/.venv/bin/pywen" ] && echo OK || echo MISSING',
                check=False,
            )
            if "MISSING" in verify:
                ops.exec_sh(container, f"ls -l /opt && ls -l {AGENT_IMAGE_PATH_IN_CONTAINER}", check=False)
    
            # 读取问题并保存一份备查（可选）
            problem_stmt_path = instance_res_dir / "problem_statement.txt"
            problem_stmt = problem_stmt_path.read_text(encoding="utf-8") if problem_stmt_path.exists() else ""
            prompt = (
                "You are tasked with resolving a GitHub issue in this repository.\n"
                "The repository is checked out at /testbed.\n\n"
                "IMPORTANT INSTRUCTIONS:\n"
                "1. ONLY modify source code files. DO NOT add, edit, or rename test files; "
                "the evaluation harness will inject official tests separately and will IGNORE yours.\n"
                "2. Make the MINIMAL change that fixes the issue. Prefer a one-line / one-function fix "
                "over a multi-function refactor. Do not introduce new abstractions or recursive helpers.\n"
                "3. Locate the ROOT CAUSE function, not the symptom. Before editing, write a minimal "
                "reproduction script from the issue's example code to confirm the bug, then trace it "
                "to the exact line that produces the wrong behavior.\n"
                "4. After your fix, run the reproduction script (and the relevant existing tests via "
                "`pytest <test_file> -x -q`) to verify the fix works. Iterate until it passes.\n"
                "5. Your final output must be a clean git diff applicable via `git apply`.\n\n"
                "Do not just acknowledge the task - you must actually implement the fix.\n\n"
                f"Issue Description:\n{problem_stmt}\n\n"
                "Start by exploring the codebase, then implement the fix.\n"
            )
            (instance_res_dir / "problem_statement_for_pywen.txt").write_text(prompt, encoding="utf-8")
    
            instance_cfg = instance_res_dir / self.config_dest.name
            shutil.copy(self.config_dest, instance_cfg)
    
            quoted_prompt = shlex.quote(prompt)
            # 在启动 pywen 前激活 conda testbed 环境，确保 pywen 及其子进程（bash_tool）都能使用正确的 Python 环境
            # 注意：这里通过 container 名称 + docker CLI + 重定向直接落盘到 /results/run.log
            # 这样 run.log 不会等 pywen 整个结束才 flush 写入，便于观察/调试；同时用 timeout 避免卡死。
            # 命令末尾加 '|| true' 防止 shell 非零退出让 docker exec 产生冗余错误信息（我们之后自己读 run.log）。
            inner_cmd = (
                "cd /testbed && "
                "source /opt/miniconda3/etc/profile.d/conda.sh && "
                "conda activate testbed && "
                f"{AGENT_IMAGE_PATH_IN_CONTAINER}/.venv/bin/pywen "
                f"--config /results/{self.config_dest.name} "
                "--permission-mode yolo "
                f"--agent {shlex.quote(self.agent_name)} "
                f"-p {quoted_prompt} "
                "> /results/run.log 2>&1 "
                "|| true"
            )
            container_id = container.id

            print(f"⏱️  Running pywen for {instance_id} (timeout={self.instance_timeout_seconds}s)...")
            try:
                subprocess.run(
                    [
                        "docker", "exec",
                        container_id,
                        "/bin/bash", "--noprofile", "--norc", "-lc", inner_cmd,
                    ],
                    timeout=self.instance_timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                print(f"⏰  {instance_id} 超时（{self.instance_timeout_seconds}s），停止 pywen 并继续")

            # 读取 run.log 用于 debug 输出
            log_path = instance_res_dir / "run.log"
            output = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.exists() else ""

            # 如果 run.log 是空或几乎是空，说明 pywen 根本没开始，把 stderr 额外打印便于定位
            if len(output.strip()) < 200:
                print(f"⚠️  {instance_id} 运行日志很短（{len(output)} 字符），可能执行异常")
                if output.strip():
                    print(output[-500:])

            patch_out = ops.exec_sh(container, "cd /testbed && git diff", check=False)
            if patch_out.strip():
                (instance_res_dir / f"{instance_id}.patch").write_text(patch_out, encoding="utf-8")
                print(f"✅ Patch saved: {instance_id}")
            else:
                print(f"⚠️  No patch generated for {instance_id}")
                # 没有 patch 时把 run.log 最后 40 行打印出来，帮助快速定位失败原因
                tail_lines = output.strip().splitlines()[-40:]
                if tail_lines:
                    print(f"---- run.log tail ({instance_id}) ----")
                    print("\n".join(tail_lines))
                    print("-------------------------------")
    
        except Exception as e:
            print(f"Error running {instance_id}: {e}")
            traceback.print_exc()
        finally:
            ops.stop_and_remove(container)


    def run_all(self):
        self.ensure_agent_image_and_cache()
        self.pull_images()

        # Check completion status
        if self.skip_completed:
            completed = [iid for iid in self.instance_ids if self._is_instance_completed(iid)]
            remaining = [iid for iid in self.instance_ids if not self._is_instance_completed(iid)]
            print(f"📊 Status: {len(completed)} completed, {len(remaining)} remaining (total: {len(self.instance_ids)})")
            if len(remaining) == 0:
                print("✅ All instances already completed!")
                return
        else:
            print(f"Running {len(self.instance_ids)} instances with {self.max_workers} workers")

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self.run_one_instance, iid): iid for iid in self.instance_ids}
            for fut in tqdm(as_completed(futures), total=len(futures)):
                iid = futures[fut]
                try:
                    fut.result()
                except Exception as e:
                    print(f"Instance {iid} crashed: {e}")

    def collect_predictions(self, instance_ids: list[str] | None = None) -> Path:
        """
        收集所有生成的 patch 文件，汇总成 predictions.json。
        
        Args:
            instance_ids: 要收集的实例 ID 列表，None 则收集所有数据集中的实例
            
        Returns:
            predictions.json 的路径
        """
        import json
        
        if instance_ids is None:
            # 与 run_all 保持一致：仅收集 self.instance_ids（即被 --limit / --instance-ids / --pattern 过滤后的列表）
            # 否则 --limit 2 执行后，collect 仍会扫全数据集，产生 300 "no patch" 的假告警
            instance_ids = list(self.instance_ids)
        else:
            # 用户显式传了 instance_ids，必须在列表范围内
            instance_ids = [iid for iid in instance_ids if iid in self.instance_ids]
        
        predictions = []
        found_count = 0
        missing_count = 0
        
        for instance_id in instance_ids:
            patch_path = self.task_results_dir / instance_id / f"{instance_id}.patch"
            
            if not patch_path.exists():
                missing_count += 1
                continue
            
            patch_content = patch_path.read_text(encoding="utf-8")
            if not patch_content.strip():
                missing_count += 1
                continue
                
            predictions.append({
                "instance_id": instance_id,
                "model_name_or_path": "pywen-agent",
                "model_patch": patch_content,
            })
            found_count += 1
        
        predictions_path = self.task_results_dir / "predictions.json"
        with open(predictions_path, "w", encoding="utf-8") as f:
            json.dump(predictions, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Collected {found_count} patches into {predictions_path}")
        if missing_count > 0:
            print(f"⚠️  {missing_count} instances have no patch")
        
        return predictions_path

def main():
    parser = argparse.ArgumentParser(
        description="Run Pywen on SWE-bench instances using official Docker images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--instance-ids", nargs="+", help="Specific instance IDs to run (e.g., django__django-11001). If not specified, runs all instances in dataset.")
    parser.add_argument("--dataset", default="SWE-bench_Lite", choices=["SWE-bench", "SWE-bench_Lite", "SWE-bench_Verified"], help="Dataset to use")
    parser.add_argument("--max-workers", type=int, default=1, help="Number of parallel workers")
    parser.add_argument("--config", type=str, default=str(Path.home() / ".pywen" / "pywen_config.yaml"), help="Pywen config file path")
    parser.add_argument("--agent", default="pywen", choices=["pywen", "codex", "claude"], help="Agent to use")
    parser.add_argument("--limit", type=int, default=None, help="Only run first N instances after filtering")
    parser.add_argument("--pattern", type=str, default=None, help="Regex to filter instance_id")
    parser.add_argument("--mode", type=str, default="expr", choices=["expr", "collect", "e2e"],
                        help="Mode: expr=only generate patches, collect=only collect patches to predictions.json, e2e=both")
    parser.add_argument("--run-id", type=str, default="pywen-agent", help="Run ID for this evaluation")
    parser.add_argument("--force", action="store_true", help="Force re-run all instances, ignoring existing results")

    args = parser.parse_args()

    # collect 模式不需要确认
    if args.mode != "collect" and not args.instance_ids:
        print("⚠️  Warning: No --instance-ids specified. Will run ALL instances in dataset.")
        print(f"   Dataset: {args.dataset}")
        print(f"   Using config: {args.config} (YAML)")
        resp = input("   Continue? [y/N]: ")
        if resp.lower() != "y":
            print("Aborted.")
            return

    evaluator = BenchmarkEvaluation(
        benchmark="SWE-bench",
        working_dir="pywen_workspace",
        config_path=args.config,
        dataset_name=args.dataset,
        max_workers=args.max_workers,
        instance_ids=args.instance_ids,
        agent_name=args.agent,
        pattern=args.pattern,
        limit=args.limit,
        force=args.force,
    )
    
    # 根据模式执行
    if args.mode in ("expr", "e2e"):
        evaluator.run_all()
    
    if args.mode in ("collect", "e2e"):
        evaluator.collect_predictions(args.instance_ids)

if __name__ == "__main__":
    main()
