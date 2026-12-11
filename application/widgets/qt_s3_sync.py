"""Optional, user-triggered S3 synchronization UI for SpineTool2.

The label reports ONLY a sync started from the GUI S3 menu. It is not an
always-on cloud monitor and does not inspect projects in the background.

No credentials are stored here: boto3 uses its standard environment/profile
credential chain. Synchronization runs off the Qt GUI thread. Remote deletion
is intentionally disabled.
"""

from __future__ import annotations

import os
from pathlib import Path

from PyQt5.QtCore import QObject, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import (
    QAction,
    QFileDialog,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
)


class _S3SyncJob(QObject):
    """One-shot worker; never touch Qt widgets from this thread."""

    transferred = pyqtSignal(str, object)
    succeeded = pyqtSignal(object)
    blocked = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, workspace: str, uri: str, endpoint: str, region: str):
        super().__init__()
        self.workspace = workspace
        self.uri = uri
        self.endpoint = endpoint
        self.region = region

    @pyqtSlot()
    def run(self):
        try:
            # Lazy import: the whole GUI can open even if boto3 is not yet
            # installed. Errors are shown in the S3 UI instead of at startup.
            from utils.s3_storage import S3Location, S3Storage, S3SyncBlocked

            storage = S3Storage(
                endpoint_url=self.endpoint or None,
                region_name=self.region or None,
            )
            result = storage.sync_up(
                self.workspace,
                S3Location.parse(self.uri),
                delete_remote=False,
                progress=self.transferred.emit,
            )
            self.succeeded.emit(result)
        except S3SyncBlocked as exc:
            self.blocked.emit({
                "reason": str(exc),
                "conflicts": list(exc.conflicts),
                "remote_only_changes": list(exc.remote_only_changes),
                "fingerprints": dict(exc.fingerprints),
            })
        except Exception as exc:
            # May be a network/permissions/partial-transfer failure. Do not
            # claim that S3 was left unchanged in this error branch.
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _S3ResolveJob(QObject):
    """Resolve a single confirmed conflict in the worker thread."""

    succeeded = pyqtSignal(object)
    blocked = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, workspace, uri, endpoint, region, relative, choice, expected):
        super().__init__()
        self.workspace = workspace
        self.uri = uri
        self.endpoint = endpoint
        self.region = region
        self.relative = relative
        self.choice = choice
        self.expected = expected

    @pyqtSlot()
    def run(self):
        try:
            from utils.s3_storage import S3Location, S3Storage, S3SyncBlocked

            storage = S3Storage(
                endpoint_url=self.endpoint or None,
                region_name=self.region or None,
            )
            result = storage.resolve_conflict(
                self.workspace,
                S3Location.parse(self.uri),
                self.relative,
                self.choice,
                expected=self.expected,
            )
            self.succeeded.emit(result)
        except S3SyncBlocked as exc:
            self.blocked.emit({
                "reason": str(exc),
                "conflicts": list(exc.conflicts),
                "remote_only_changes": list(exc.remote_only_changes),
                "fingerprints": {},
            })
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _S3BrowseJob(QObject):
    succeeded = pyqtSignal(object)
    blocked = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, config):
        super().__init__()
        self.config = config

    @pyqtSlot()
    def run(self):
        try:
            from utils.s3_storage import S3Storage
            storage = S3Storage(self.config.endpoint, self.config.region)
            projects = storage.list_projects(self.config.bucket, self.config.prefix)
            self.succeeded.emit({'operation': 'list-projects', 'projects': projects, 'config': self.config})
        except Exception as exc:
            self.failed.emit(f'{type(exc).__name__}: {exc}')


class _S3DownloadJob(QObject):
    transferred = pyqtSignal(str, object)
    succeeded = pyqtSignal(object)
    blocked = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, config, project, folder):
        super().__init__()
        self.config, self.project, self.folder = config, project, folder

    @pyqtSlot()
    def run(self):
        try:
            from utils.s3_storage import S3Storage, S3Location
            storage = S3Storage(self.config.endpoint, self.config.region)
            location = S3Location(self.config.bucket, self.project)
            if storage.load_remote_manifest(location) is None:
                raise ValueError('Project manifest not found')
            result = storage.download_tree(location, self.folder, self.transferred.emit)
            if not result['manifest_found']:
                raise ValueError('Project manifest disappeared')
            self.succeeded.emit({**result, 'destination': self.folder})
        except Exception as exc:
            self.failed.emit(f'{type(exc).__name__}: {exc}')


class _S3ImageJob(QObject):
    succeeded = pyqtSignal(object)
    blocked = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, config, image=None, destination=None):
        super().__init__()
        self.config, self.image, self.destination = config, image, destination

    @pyqtSlot()
    def run(self):
        try:
            from utils.s3_storage import S3Storage
            from utils.s3_images import list_images, download_image, images_prefix
            client = S3Storage(self.config.endpoint, self.config.region).client
            if self.image is None:
                items = list_images(client, self.config.bucket, images_prefix(self.config.prefix))
                result = {'operation': 'list-images', 'images': items, 'config': self.config}
            else:
                result = download_image(client, self.config.bucket, self.image, self.destination)
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(f'{type(exc).__name__}: {exc}')


class S3SyncController(QObject):
    """A small status-bar indicator with an explicit S3 sync menu action."""

    def __init__(self, main_window, status_bar):
        super().__init__(main_window)
        self._main_window = main_window
        self._thread = None
        self._worker = None
        self._busy = False
        self._progress_files = 0
        self._progress_bytes = 0
        self._last_workspace = str(Path.home())
        self._last_uri = ""
        self._sync_context = None
        self._pending_resolution = None
        self._last_endpoint = os.environ.get("SPINETOOL_S3_ENDPOINT", "")
        self._region = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")

        self.label = QLabel("☁ S3: не проверялось", main_window)
        self.label.setObjectName("spinetoolS3StatusIndicator")
        self.label.setToolTip(
            "Статус последней операции S3, запущенной из меню S3. "
            "Фоновая синхронизация и мониторинг внешних изменений не включены."
        )
        status_bar.addPermanentWidget(self.label)
        self.action = None
        self.browse_action = None
        self._pending_download = None
        self.open_downloaded = None
        self.current_project_file = None
        self.current_action = None
        self.image_action = None
        self._pending_image = None

    @property
    def is_busy(self) -> bool:
        return self._busy

    def add_menu(self, menu_bar):
        menu = menu_bar.addMenu("S3")
        self.action = QAction("Синхронизировать папку в S3…", self._main_window)
        self.action.setToolTip(
            "Без удаления облачных файлов. Обнаруженные конфликты блокируют запись."
        )
        self.action.triggered.connect(self._ask_and_sync)
        menu.addAction(self.action)
        self.browse_action = QAction("Скачать и открыть проект из S3…", self._main_window)
        self.browse_action.triggered.connect(self._browse)
        menu.addAction(self.browse_action)
        self.current_action = QAction("Отправить текущий сохранённый проект в S3…", self._main_window)
        self.current_action.triggered.connect(self._sync_current)
        menu.addAction(self.current_action)
        self.image_action = QAction("Скачать исходный TIFF из S3…", self._main_window)
        self.image_action.triggered.connect(self._browse_images)
        menu.addAction(self.image_action)
        return menu

    def _config(self):
        try:
            from utils.s3_config import S3Config
            return S3Config.load()
        except Exception as exc:
            QMessageBox.warning(self._main_window, "S3 — настройки", str(exc))
            return None

    def _set_actions(self, enabled):
        for action in (self.action, self.browse_action, self.current_action, self.image_action):
            if action is not None:
                action.setEnabled(enabled)

    def _browse(self):
        if self._busy:
            return
        config = self._config()
        if config is None:
            return
        self._busy = True
        self._set_actions(False)
        self._set_status("получение списка проектов…")
        self._launch_worker(_S3BrowseJob(config))

    def _select_download(self, result):
        config = result['config']
        projects = result['projects']
        self._set_status(f"найдено проектов: {len(projects)}")
        if not projects:
            QMessageBox.information(self._main_window, "S3", "Проекты с манифестом не найдены.")
            return
        project, ok = QInputDialog.getItem(self._main_window, "S3 — проекты", "Выберите проект:", projects, 0, False)
        if not ok:
            return
        folder = QFileDialog.getExistingDirectory(self._main_window, "Выберите пустую папку для скачивания", self._last_workspace)
        if not folder:
            return
        if any(Path(folder).iterdir()):
            QMessageBox.warning(self._main_window, "S3", "Папка должна быть пустой. Существующие файлы не перезаписываются.")
            return
        self._pending_download = (config, project, folder)
        self._start_download_if_ready()

    def _start_download_if_ready(self):
        if self._busy or self._pending_download is None:
            return
        args = self._pending_download
        self._pending_download = None
        self._busy = True
        self._progress_files = self._progress_bytes = 0
        self._set_actions(False)
        self._set_status("скачивание…")
        self._launch_worker(_S3DownloadJob(*args))

    def _browse_images(self):
        if self._busy:
            return
        config = self._config()
        if config is None:
            return
        self._busy = True
        self._set_actions(False)
        self._set_status("получение списка TIFF…")
        self._launch_worker(_S3ImageJob(config))

    def _select_image(self, result):
        from utils.s3_images import safe_default_name
        images = result['images']
        self._set_status(f"найдено TIFF: {len(images)}")
        if not images:
            QMessageBox.information(self._main_window, "S3", "Исходные TIFF не найдены в разделе снимков.")
            return
        keys = [item['key'] for item in images]
        key, ok = QInputDialog.getItem(self._main_window, "S3 — снимки", "Выберите TIFF:", keys, 0, False)
        if not ok:
            return
        image = images[keys.index(key)]
        suggested = str(Path(self._last_workspace) / safe_default_name(key))
        destination, _ = QFileDialog.getSaveFileName(self._main_window, "Сохранить TIFF", suggested, "TIFF (*.tif *.tiff)")
        if not destination:
            return
        if Path(destination).exists():
            QMessageBox.warning(self._main_window, "S3", "Файл уже существует. Выберите новое имя.")
            return
        self._pending_image = (result['config'], image, destination)
        self._start_image_if_ready()

    def _start_image_if_ready(self):
        if self._busy or self._pending_image is None:
            return
        args = self._pending_image
        self._pending_image = None
        self._busy = True
        self._set_actions(False)
        self._set_status("скачивание TIFF…")
        self._launch_worker(_S3ImageJob(*args))

    def _set_status(self, text: str, tooltip: str = "") -> None:
        self.label.setText("☁ S3: " + text)
        if tooltip:
            self.label.setToolTip(tooltip)

    def _ask_and_sync(self):
        if self._busy:
            return

        workspace = QFileDialog.getExistingDirectory(
            self._main_window,
            "Локальная папка проекта для S3",
            self._last_workspace,
        )
        if not workspace:
            return

        self._confirm_sync(workspace)

    def _sync_current(self):
        if self._busy:
            return
        value = self.current_project_file() if self.current_project_file else None
        if not value:
            QMessageBox.information(self._main_window, "S3", "Сначала откройте проект.")
            return
        description = Path(value)
        if not description.is_file() or description.name != 'project_description.json':
            QMessageBox.warning(self._main_window, "S3", "Не найден project_description.json текущего проекта.")
            return
        answer = QMessageBox.question(self._main_window, "S3", "Будет отправлено сохранённое состояние на диске. Убедитесь, что проект сохранён, обработка завершена и во время передачи файлы не изменяются. Продолжить?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer == QMessageBox.Yes:
            self._confirm_sync(str(description.parent))

    def _confirm_sync(self, workspace):
        config = self._config()
        if config is None:
            return
        name, accepted = QInputDialog.getText(
            self._main_window, "S3 — имя проекта", "Имя проекта в облаке:",
            QLineEdit.Normal, Path(workspace).name,
        )
        if not accepted:
            return
        name = name.strip()
        if not name or name in ('.', '..') or any(c in name for c in '/\\:'):
            QMessageBox.warning(self._main_window, "S3", "Недопустимое имя проекта.")
            return
        uri = f"s3://{config.bucket}/{config.prefix}/{name}"
        endpoint = config.endpoint
        self._region = config.region

        question = (
            "Синхронизировать локальную папку с S3?\n\n"
            f"Локальная папка:\n{workspace}\n\n"
            f"S3:\n{uri}\n\n"
            "Удаление объектов в облаке отключено. "
            "При конфликте запись будет заблокирована.\n\n"
            "Используйте только тестовые данные до проверки всей интеграции."
        )
        answer = QMessageBox.question(
            self._main_window,
            "Подтверждение S3 синхронизации",
            question,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return

        self._last_workspace = workspace
        self._last_uri = uri
        self._last_endpoint = endpoint
        self.start_sync(workspace, uri, endpoint, self._region)

    def start_sync(self, workspace: str, uri: str, endpoint: str = "", region: str = ""):
        """Start a real S3 sync; called only after explicit user confirmation."""
        if self._busy:
            raise RuntimeError("A S3 synchronization is already in progress")
        self._busy = True
        self._progress_files = 0
        self._progress_bytes = 0
        self._set_actions(False)
        self._sync_context = (workspace, uri, endpoint, region)
        self._set_status("синхронизация…", f"Папка: {workspace}\nS3: {uri}")
        self._launch_worker(_S3SyncJob(workspace, uri, endpoint, region))

    def _launch_worker(self, worker):
        self._thread = QThread(self._main_window)
        self._worker = worker
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        if hasattr(self._worker, "transferred"):
            self._worker.transferred.connect(self._on_transferred)
        self._worker.succeeded.connect(self._on_succeeded)
        self._worker.blocked.connect(self._on_blocked)
        self._worker.failed.connect(self._on_failed)
        self._worker.succeeded.connect(self._thread.quit)
        self._worker.blocked.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    @pyqtSlot(str, object)
    def _on_transferred(self, relative: str, size: int):
        self._progress_files += 1
        self._progress_bytes += int(size)
        self._set_status(
            f"передано {self._progress_files} файл(ов)",
            f"Последний файл: {relative}\n"
            f"Передано: {self._progress_bytes / (1024 * 1024):.3f} MiB",
        )

    @pyqtSlot(object)
    def _on_succeeded(self, result):
        if result.get("operation") == "list-images":
            self._select_image(result)
            return
        if result.get("operation") == "download-image":
            self._set_status("TIFF скачан")
            verification = "SHA-256 проверен." if result['sha256_verified'] else "Размер проверен; SHA-256 в метаданных S3 отсутствует."
            QMessageBox.information(self._main_window, "S3 — снимок скачан", f"Файл: {result['destination']}\n{verification}\nСоздайте проект через File и выберите этот TIFF как исходное изображение.")
            return
        if result.get("operation") == "list-projects":
            self._select_download(result)
            return
        if result.get("operation") == "download":
            folder = Path(result['destination'])
            self._set_status(f"скачано: {result['files']} файл(ов)")
            description = folder / 'project_description.json'
            message = f"Папка: {folder}\nПроверено SHA-256: {result['verified_files']} файл(ов)."
            if description.is_file() and self.open_downloaded is not None:
                if QMessageBox.question(self._main_window, "S3", message + "\nОткрыть проект?", QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes:
                    self.open_downloaded(str(description))
            else:
                QMessageBox.information(self._main_window, "S3 — скачивание", message)
            return
        if result.get("operation") == "resolve-conflict":
            labels = {
                "cloud": "облачная версия выбрана",
                "local": "локальная версия выбрана",
                "both": "обе версии сохранены",
            }
            choice = result["choice"]
            details = (
                f"Файл: {result['file']}\n"
                f"Сохранённая локальная копия: {result.get('retained_local') or result.get('local_backup') or '—'}\n"
                f"Резервная копия в S3: {result.get('remote_backup') or '—'}\n"
                "Другие конфликты могут сохраняться; повторите синхронизацию."
            )
            self._set_status(labels[choice], details)
            QMessageBox.information(
                self._main_window,
                "S3 — выбор версии выполнен",
                labels[choice] + "\n\n" + details,
            )
            return
        uploaded = result.get("files", 0)
        transferred_bytes = result.get("bytes", 0)
        speed = result.get("mib_per_second")
        speed_text = (
            f"Средняя скорость операции загрузки через S3 API: {speed} MiB/s.\n"
            if uploaded and speed is not None else ""
        )
        self._set_status(
            f"PASS · {uploaded} файл(ов)",
            "Последняя ручная синхронизация прошла успешно.\n"
            f"Передано: {transferred_bytes} байт.\n"
            f"Новых или изменённых: {result.get('changed_or_new', 0)}.\n"
            + speed_text
            + "Это не измерение чистой скорости сети. "
            "Облако не отслеживается автоматически.",
        )

    @pyqtSlot(object)
    def _on_blocked(self, details):
        conflicts = details.get("conflicts", [])
        remote_only = details.get("remote_only_changes", [])
        fingerprints = details.get("fingerprints", {})
        self._set_status(
            "КОНФЛИКТ · запись остановлена",
            f"Конфликты: {len(conflicts)}; "
            f"изменено только в облаке: {len(remote_only)}",
        )
        summary = (
            "Обнаружены расхождения. Запись заблокирована.\n\n"
            f"Конфликты: {', '.join(conflicts) or 'нет'}\n"
            f"Изменения только в S3: {', '.join(remote_only) or 'нет'}\n\n"
            f"Причина: {details.get('reason', '')}\n"
        )
        # Only same-path files actually present both locally and in S3 can be
        # resolved automatically. Missing/deleted files require manual review.
        eligible = [
            name for name in sorted(set(conflicts) | set(remote_only))
            if fingerprints.get(name, {}).get("local") is not None
            and fingerprints.get(name, {}).get("remote") is not None
        ]
        if not eligible or not self._sync_context:
            QMessageBox.warning(
                self._main_window,
                "S3 — синхронизация заблокирована",
                summary + "\nВыбор версий для этого типа расхождения недоступен.",
            )
            return

        relative = eligible[0]
        if len(eligible) > 1:
            relative, accepted = QInputDialog.getItem(
                self._main_window,
                "S3 — выбор конфликтующего файла",
                "Разрешаем по одному файлу. Выберите:",
                eligible, 0, False,
            )
            if not accepted:
                return

        dialog = QMessageBox(self._main_window)
        dialog.setIcon(QMessageBox.Warning)
        dialog.setWindowTitle("S3 — выбрать версию файла")
        dialog.setText(summary + f"\nФайл: {relative}\nВыберите действие:")
        dialog.setInformativeText(
            "Облачная: локальная версия сначала сохраняется в резервную копию.\n"
            "Локальная: облачная версия и манифест сначала сохраняются в S3-резерв.\n"
            "Обе: локальная версия сохраняется под новым именем, а исходный "
            "путь занимает облачная версия.\n"
            "Операция применится только к выбранному файлу."
        )
        cloud_btn = dialog.addButton("Взять облачную", QMessageBox.ActionRole)
        local_btn = dialog.addButton("Взять локальную", QMessageBox.ActionRole)
        both_btn = dialog.addButton("Сохранить обе", QMessageBox.ActionRole)
        dialog.addButton("Отмена", QMessageBox.RejectRole)
        dialog.exec()
        selected = dialog.clickedButton()
        choices = {cloud_btn: "cloud", local_btn: "local", both_btn: "both"}
        choice = choices.get(selected)
        if choice is None:
            return
        extra = (
            "Выбрана локальная версия. Действующая облачная версия будет "
            "заменена ПОСЛЕ создания S3-резервной копии."
            if choice == "local" else
            "Существующая версия сохранится в отдельной копии до замены файла."
        )
        answer = QMessageBox.question(
            self._main_window,
            "S3 — подтвердите выбор версии",
            f"Файл: {relative}\n\n{extra}\n\nПродолжить?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self._pending_resolution = (
            *self._sync_context,
            relative,
            choice,
            dict(fingerprints[relative]),
        )
        self._start_pending_if_ready()

    def _start_pending_if_ready(self):
        if self._busy or not self._pending_resolution:
            return
        args = self._pending_resolution
        self._pending_resolution = None
        self._busy = True
        self._set_actions(False)
        self._set_status("выбор версии…", f"Файл: {args[4]}\nДействие: {args[5]}")
        self._launch_worker(_S3ResolveJob(*args))

    @pyqtSlot(str)
    def _on_failed(self, error: str):
        self._set_status(
            "ОШИБКА · проверьте S3",
            "Операция завершилась с ошибкой; возможна частичная передача.",
        )
        QMessageBox.critical(
            self._main_window,
            "S3 — ошибка синхронизации",
            "Синхронизация не завершена. Если произошла ошибка во время "
            "загрузки, в S3 могли остаться частично переданные данные.\n\n"
            + error,
        )

    @pyqtSlot()
    def _on_thread_finished(self):
        self._busy = False
        self._set_actions(True)
        self._worker = None
        self._thread = None
        if self._pending_resolution is not None:
            QTimer.singleShot(0, self._start_pending_if_ready)
        elif self._pending_download is not None:
            QTimer.singleShot(0, self._start_download_if_ready)
        elif self._pending_image is not None:
            QTimer.singleShot(0, self._start_image_if_ready)
