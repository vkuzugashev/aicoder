"""
ЕДИНОЕ RAG ХРАНИЛИЩЕ
ChromaDB для кода + истории диалога + решений
"""
import os
import sys
import time
import hashlib
import asyncio
from pathlib import Path
from typing import List, Optional
from datetime import datetime

from ..config import config
from ..tools.file_tools import read_text_auto
from langchain_core.documents import Document

class RAGStore:
    """Единое хранилище: код проекта + история диалога + решения"""

    enabled = True  # у заглушки _NoRAG стоит False

    def __init__(self):
        self.embeddings = None
        self.code_store = None
        self.memory_store = None
        self._initialized = False
        self._memory_ids = set()  # ID уже сохранённых записей памяти (дедупликация)
        # Ленивая инициализация - вызвать явно
    
    @staticmethod
    def _content_id(kind: str, text: str) -> str:
        """Стабильный ID записи: одинаковый текст -> одинаковый ID"""
        return hashlib.sha1(f"{kind}\n{text.strip()}".encode("utf-8", errors="replace")).hexdigest()

    @staticmethod
    def _chunk_text(text: str, limit: int) -> List[str]:
        """Режет длинный текст на куски не длиннее limit (по границам строк).

        Регресс: раньше стояло `content[:2000]` — всё, что было ниже 2000-го
        символа (итог теста, вывод diff, кусок диалога), в память не попадало
        вовсе и молча терялось.
        """
        text = (text or "").strip()
        if not text:
            return []
        if len(text) <= limit:
            return [text]
        parts: List[str] = []
        buf = ""
        for line in text.splitlines(keepends=True):
            if len(line) > limit:            # одна гигантская строка — дорезаем по символам
                if buf:
                    parts.append(buf)
                    buf = ""
                parts.extend(line[i:i + limit] for i in range(0, len(line), limit))
                continue
            if len(buf) + len(line) > limit:
                parts.append(buf)
                buf = line
            else:
                buf += line
        if buf:
            parts.append(buf)
        return [p for p in (x.strip("\n") for x in parts) if p]

    @staticmethod
    def _excerpt(text: str, limit: int) -> str:
        """Кусок текста с явной меткой обрезки.

        Модель должна видеть, что данных меньше, чем в источнике: без отметки
        обрубленный вывод читается как полный ответ поиска.
        """
        text = text or ""
        if len(text) <= limit:
            return text
        return (text[:limit].rstrip()
                + f"\n… [обрезано: пропущено {len(text) - limit} симв. — "
                  f"полный текст в индексе, ищи по source/дате]")

    @staticmethod
    def _part_note(metadata: dict) -> str:
        """«часть 2/5» для записей, нарезанных при сохранении."""
        total = int((metadata or {}).get("chunks", 1) or 1)
        if total <= 1:
            return ""
        return f" [часть {(metadata or {}).get('chunk', 1)}/{total}]"
    
    def _memory_exists(self, doc_id: str) -> bool:
        """Есть ли запись в памяти (сначала быстрый кэш процесса, затем Chroma)"""
        if doc_id in self._memory_ids:
            return True
        try:
            if self.memory_store.get(ids=[doc_id]).get('ids'):
                self._memory_ids.add(doc_id)
                return True
        except Exception:
            pass
        return False
    
    def _init_stores(self):
        """Инициализация ChromaDB коллекций (один раз)"""
        if self._initialized:
            return
        
        try:
            from langchain_chroma import Chroma
            from langchain_huggingface import HuggingFaceEmbeddings
            
            print("Initializing RAG stores...")
            
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                cache_folder=str(config.EMBEDDINGS_DIR)
            )
            
            code_dir = config.CHROMA_DIR / "code"
            memory_dir = config.CHROMA_DIR / "memory"
            
            code_dir.mkdir(parents=True, exist_ok=True)
            memory_dir.mkdir(parents=True, exist_ok=True)
            
            self.code_store = Chroma(
                embedding_function=self.embeddings,
                persist_directory=str(code_dir)
            )
            
            self.memory_store = Chroma(
                embedding_function=self.embeddings,
                persist_directory=str(memory_dir)
            )
            
            # Статистика
            try:
                code_count = self.code_store._collection.count()
                mem_count = self.memory_store._collection.count()
                print(f"[RAG] {code_count} документов кода, {mem_count} записей истории")
            except Exception as e:
                print(f"[WARNING] Could not get collection counts: {e}")
            
            self._initialized = True
            print("[RAG] Готово")
            
        except Exception as e:
            print(f"[ERROR] Ошибка инициализации RAG: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    # ===== ДЛЯ КОДА =====
    def index_directory(self, directory: str, files_extensions, force: bool = False):
        """
        Индексация кода. Если в хранилище уже есть документы, повторно не индексирует.
        force=True - очистить коллекцию кода и проиндексировать заново.
        """
        
        # Инициализация при первом использовании
        if not self._initialized:
            self._init_stores()
    
        if force:
            self._clear_code_store()
        elif self._is_indexed():
            print(f"[RAG] Код уже проиндексирован ({self.get_stats()['code_docs']} чанков), пропуск")
            return
        
        docs = []
        path = Path(directory)
        
        if not path.exists():
            print(f"[ERROR] Директория не найдена: {directory}")
            return
        
        # Этап 1: Сканирование
        print(f"\n[SCAN] Сканирование: {directory}")
        files_to_index = []
                
        allowed = self._normalize_extensions(files_extensions)
        
        for file_path in path.rglob("*"):
            if not file_path.is_file():
                continue
            if allowed is not None and file_path.suffix.lower() not in allowed:
                continue
            rel_parts = file_path.relative_to(path).parts
            if any(d in config.IGNORE_DIRS for d in rel_parts[:-1]):
                continue
            try:
                if file_path.stat().st_size > config.RAG_MAX_FILE_SIZE:
                    continue
            except OSError:
                continue
            if self._is_binary(file_path):
                continue
            files_to_index.append(file_path)
        
        if not files_to_index:
            print("[WARN] Нет файлов для индексации")
            return
        
        print(f"   Найдено файлов: {len(files_to_index)}")
        
        # Этап 2: Загрузка с прогресс-баром
        print(f"\n[LOAD] Загрузка файлов:")
        errors = 0
        
        for i, file_path in enumerate(files_to_index):
            # Прогресс-бар
            percent = (i + 1) / len(files_to_index) * 100
            bar_len = 30
            filled = int(bar_len * (i + 1) / len(files_to_index))
            bar = '#' * filled + '-' * (bar_len - filled)
            
            print(f"\r   [{bar}] {percent:5.1f}%  {i+1}/{len(files_to_index)}  "
                f"OK{i+1-errors} ERR{errors}", end="", flush=True)
            
            try:
                text, _ = read_text_auto(file_path)
                if not text.strip():
                    continue
                docs.append(Document(
                    page_content=text,
                    metadata={'source': str(file_path.relative_to(path))}
                ))
            except Exception as e:
                errors += 1
                print(f"\nError loading {file_path}: {e}", file=sys.stderr)
        
        print()  # Новая строка после прогресс-бара
        
        if not docs:
            print("[WARN] Нет документов для индексации")
            return
        
        # Этап 3: Разбиение на чанки с прогресс-баром
        print(f"\n[CHUNK] Разбиение на чанки...")
        
        splitter = None
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.RAG_CHUNK_SIZE,
            chunk_overlap=config.RAG_CHUNK_OVERLAP
        )
        
        chunks = splitter.split_documents(docs)
        
        # Детерминированные ID чанков: повторная запись того же чанка не создаёт дубль
        seen = {}
        chunk_ids = []
        for chunk in chunks:
            base = self._content_id(chunk.metadata.get('source', ''), chunk.page_content)
            seen[base] = seen.get(base, 0) + 1
            chunk_ids.append(base if seen[base] == 1 else f"{base}-{seen[base]}")
        
        # Прогресс-бар для чанков
        bar_filled = 30
        bar = '#' * bar_filled
        print(f"   [{bar}] 100.0%  {len(chunks)} чанков создано")
        
        # Этап 4: Сохранение с прогресс-баром
        print(f"\n[SAVE] Сохранение в хранилище:")
        
        batch_size = 500
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            batch_num = i // batch_size + 1
            total_batches = (len(chunks) + batch_size - 1) // batch_size
            
            percent = batch_num / total_batches * 100
            filled = int(bar_len * batch_num / total_batches)
            bar = '#' * filled + '-' * (bar_len - filled)
            
            print(f"\r   [{bar}] {percent:5.1f}%  пакет {batch_num}/{total_batches}", end="", flush=True)
            
            self.code_store.add_documents(batch, ids=chunk_ids[i:i+batch_size])
        
        print()  # Новая строка
        
        # Итог
        print(f"\n{'='*50}")
        print(f"[DONE] ИНДЕКСАЦИЯ ЗАВЕРШЕНА")
        print(f"{'='*50}")
        print(f"   Файлов:      {len(files_to_index)}")
        print(f"   Документов:   {len(docs)}")
        print(f"   Чанков:       {len(chunks)}")
        print(f"   Ошибок:       {errors}")
        print(f"{'='*50}\n")
    
    def _is_indexed(self) -> bool:
        """Есть ли в коллекции кода хотя бы один документ"""
        if not self._initialized:
            self._init_stores()
        try:
            return self.code_store._collection.count() > 0
        except Exception:
            return False
    
    def _clear_code_store(self):
        """Удаляет все документы из коллекции кода"""
        try:
            ids = self.code_store.get().get('ids', [])
            if ids:
                self.code_store.delete(ids=ids)
                print(f"[RAG] Очищено {len(ids)} чанков кода")
        except Exception as e:
            print(f"[WARNING] Не удалось очистить коллекцию кода: {e}")

    # ===== ПОЛНАЯ ОЧИСТКА (команда CLI reset) =====

    def _clear_unopened(self, name: str) -> int:
        """
        Очистка коллекции, которую этот процесс ещё не открывал.

        Если _init_stores() не вызывалась, Chroma в процессе не поднималась и файлы
        никто не держит — каталог можно просто удалить (на Windows это единственный
        способ: открытую базу удалить нельзя). Следующая инициализация создаст его
        заново пустым.
        Возвращает -1, если каталог удалён (число записей неизвестно), иначе 0.
        """
        from ..utils.reset import remove_tree
        target = config.CHROMA_DIR / name
        if not target.exists():
            return 0
        return -1 if remove_tree(target) else 0

    def clear_code(self) -> int:
        """
        Полностью очищает индекс кода.

        Открытая Chroma — reset_collection (удаляет и пересоздаёт коллекцию через API,
        каталог трогать нельзя: база занята процессом). Неоткрытая — удаление каталога.
        Возвращает число удалённых чанков (-1, если каталог удалён целиком).
        """
        if not self._initialized:
            return self._clear_unopened("code")
        try:
            count = self.code_store._collection.count()
            self.code_store.reset_collection()
            return int(count)
        except Exception as e:
            print(f"[WARNING] Не удалось очистить индекс кода: {e}")
            return 0

    def clear_memory(self) -> int:
        """
        Полностью очищает RAG-память диалога.

        Кэш _memory_ids (дедупликация в процессе) тоже сбрасывается: иначе после
        очистки он считал бы старые записи уже сохранёнными и новые не добавлялись бы.
        Возвращает число удалённых записей (-1, если каталог удалён целиком).
        """
        self._memory_ids.clear()
        if not self._initialized:
            return self._clear_unopened("memory")
        try:
            count = self.memory_store._collection.count()
            self.memory_store.reset_collection()
            return int(count)
        except Exception as e:
            print(f"[WARNING] Не удалось очистить память диалога: {e}")
            return 0

    @staticmethod
    def _normalize_extensions(extensions) -> Optional[set]:
        """None - любые файлы (пусто или '.*'), иначе множество вида {'.py', '.js'}"""
        if isinstance(extensions, str):
            extensions = extensions.split(',')
        result = set()
        for ext in extensions or []:
            ext = ext.strip().lower()
            if not ext:
                continue
            if ext in ('.*', '*'):
                return None
            result.add(ext if ext.startswith('.') else f'.{ext}')
        return result or None

    @staticmethod
    def _is_binary(file_path: Path) -> bool:
        """Бинарный файл определяется по нулевому байту в начале"""
        try:
            with open(file_path, 'rb') as f:
                return b'\x00' in f.read(4096)
        except OSError:
            return True

    def _mark_indexed(self, directory: str):
        """Сохраняет отметку об индексации (опционально)"""
        # Можно сохранить в отдельную коллекцию или файл
        pass


    def search_code(self, query: str, k: int = 5) -> str:
        """Поиск по коду"""
        if not self._initialized:
            self._init_stores()
        
        docs = self.code_store.similarity_search(query, k=k)
        if not docs:
            return "Ничего не найдено в коде"
        
        return "\n\n".join([
            f"[FILE] {d.metadata.get('source', '?')}{self._part_note(d.metadata)}:\n"
            f"{self._excerpt(d.page_content, 500)}"
            for d in docs
        ])    
    

    # ===== ДЛЯ ИСТОРИИ ДИАЛОГА =====
    

    def add_message(self, msg, importance: float = 0.5):
        """Добавляет сообщение в историю (длинное — частями, а не обрезком)."""
        if not self._initialized:
            self._init_stores()
        
        content = msg.content if hasattr(msg, 'content') else str(msg)
        if not content or len(content) < 10:
            return
        
        from langchain_core.messages import HumanMessage
        role = 'user' if isinstance(msg, HumanMessage) else 'assistant'
        
        # Дедупликация — по всему сообщению, нарезка — по chunk-лимитам:
        # раньше content[:2000] отрезал хвост без следа.
        base_id = self._content_id(f"message:{role}", content)
        if self._memory_exists(base_id):
            return  # дубль - уже сохранено

        pieces = self._chunk_text(content, 2000)
        if not pieces:
            return
        docs, ids = [], []
        stamp = time.time()
        for i, piece in enumerate(pieces, start=1):
            docs.append(Document(
                page_content=piece,
                metadata={
                    'type': 'message',
                    'role': role,
                    'importance': importance,
                    'timestamp': stamp,
                    'is_decision': importance > 0.7,
                    'chunk': i,
                    'chunks': len(pieces),
                    'group': base_id,
                }
            ))
            ids.append(base_id if len(pieces) == 1 else f"{base_id}-{i}")

        self.memory_store.add_documents(docs, ids=ids)
        # Помечаем группу сохранённой: повтор того же сообщения не нарезается заново
        self._memory_ids.add(base_id)
        self._memory_ids.update(ids)
    
    def add_decision(self, text: str):
        """Добавляет важное решение (одинаковые решения не дублируются)."""
        if not self._initialized:
            self._init_stores()
        
        body = (text or "").strip()
        if not body:
            return
        base_id = self._content_id("decision", body)
        if self._memory_exists(base_id):
            return  # дубль - уже сохранено

        docs, ids = [], []
        stamp = time.time()
        pieces = self._chunk_text(body, 1000)
        # [DECISION] входит в первый кусок, а не отрезает 1000 символов целиком
        for i, piece in enumerate(pieces, start=1):
            docs.append(Document(
                page_content=(f"[DECISION] {piece}" if i == 1 else piece),
                metadata={
                    'type': 'decision',
                    'importance': 1.0,
                    'timestamp': stamp,
                    'is_decision': True,
                    'chunk': i,
                    'chunks': len(pieces),
                    'group': base_id,
                    'source': 'decision',
                }
            ))
            ids.append(base_id if i == 1 else f"{base_id}-{i}")

        self.memory_store.add_documents(docs, ids=ids)
        self._memory_ids.add(base_id)
        self._memory_ids.update(ids)
    
    def search_memory(self, query: str, k: int = 10) -> str:
        """Поиск по истории диалога"""
        if not self._initialized:
            self._init_stores()
        
        docs = self.memory_store.similarity_search(query, k=k)
        if not docs:
            return "История пуста"
        
        results = []
        for doc in docs:
            role = doc.metadata.get('role', '?')
            prefix = '[USER]' if role == 'user' else '[AI]'
            stamp = doc.metadata.get('timestamp')
            when = f" {datetime.fromtimestamp(stamp).strftime('%d.%m %H:%M')}" if stamp else ""
            results.append(f"{prefix}{when}{self._part_note(doc.metadata)} "
                           f"{self._excerpt(doc.page_content, 300)}")
        
        return "\n\n".join(results)
    
    def get_decisions(self, limit: int = 15) -> str:
        """Получает последние важные решения"""
        if not self._initialized:
            self._init_stores()
        
        # Ищем документы с is_decision=True
        docs = self.memory_store.similarity_search(
            "решение создание файла прогресс",  # Общий запрос для решений
            k=limit,
            filter={"is_decision": True}
        )
        
        if not docs:
            # Если нет с фильтром — ищем все
            docs = self.memory_store.similarity_search(
                "важное решение создан файл модуль",
                k=limit
            )
        
        if not docs:
            return "Нет записей о решениях"
        
        # Сортируем по времени
        docs.sort(key=lambda d: d.metadata.get('timestamp', 0), reverse=True)
        
        return "\n".join([
            f"{self._excerpt(doc.page_content, 300)}{self._part_note(doc.metadata)}"
            for doc in docs[:limit]
        ])
    
    def get_recent_context(self, query: str, limit: int = 10) -> str:
        """Получает релевантный контекст: код + история"""
        if not self._initialized:
            self._init_stores()
        
        code_docs = self.code_store.similarity_search(query, k=3)
        mem_docs = self.memory_store.similarity_search(query, k=5)
        
        parts = []
        
        if code_docs:
            parts.append("[CODE]\n" + "\n".join([
                f"  {d.metadata.get('source', '?')}{self._part_note(d.metadata)}: "
                f"{self._excerpt(d.page_content, 200)}"
                for d in code_docs
            ]))
        
        if mem_docs:
            parts.append("[HISTORY]\n" + "\n".join([
                f"  [{m.metadata.get('role', '?')}]{self._part_note(m.metadata)} "
                f"{self._excerpt(m.page_content, 200)}"
                for m in mem_docs
            ]))
        
        return "\n\n".join(parts) if parts else "Ничего не найдено"
    
    def get_stats(self) -> dict:
        """Реальные счётчики документов (хранилище инициализируется при необходимости)"""
        try:
            if not self._initialized:
                self._init_stores()
            return {
                'code_docs': self.code_store._collection.count(),
                'memory_docs': self.memory_store._collection.count()
            }
        except Exception as e:
            print(f"[WARNING] Не удалось получить статистику RAG: {e}")
            return {'code_docs': 0, 'memory_docs': 0}


# Глобальное хранилище - ленивая инициализация через функцию

class _NoRAG:
    """
    Заглушка для RAG_ENABLED=false.

    Нужна, чтобы ни одна точка вызова (баннер, индексация, память, инструменты)
    не притащила Chroma и sentence-transformers: тяжёлые модули импортируются
    только внутри _init_stores(), а до неё с заглушкой дело не доходит.
    """

    enabled = False

    _OFF = "RAG отключён (RAG_ENABLED=false): поиск по коду и истории недоступен."

    def search_code(self, query: str, k: int = 5) -> str:
        return self._OFF

    def search_memory(self, query: str, k: int = 10) -> str:
        return self._OFF

    def get_decisions(self, limit: int = 15) -> str:
        return self._OFF

    def get_recent_context(self, query: str, limit: int = 10) -> str:
        return ""

    def add_message(self, msg, importance: float = 0.5) -> None:
        return None

    def add_decision(self, text: str) -> None:
        return None

    def index_directory(self, directory, files_extensions=None, force: bool = False) -> None:
        print("[RAG] Отключён (RAG_ENABLED=false), индексация пропущена")

    def clear_code(self) -> int:
        return 0

    def clear_memory(self) -> int:
        return 0

    def get_stats(self) -> dict:
        return {"code_docs": 0, "memory_docs": 0}


def get_rag_store():
    """RAGStore с ленивой инициализацией либо заглушка, если RAG_ENABLED=false"""
    global rag
    if rag is None:
        rag = RAGStore() if config.RAG_ENABLED else _NoRAG()
    return rag

# Сохраняем старую переменную rag для совместимости
rag = None
