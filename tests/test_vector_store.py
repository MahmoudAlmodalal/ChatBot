import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.collection = Mock()
        chroma = ModuleType("chromadb")
        chroma.PersistentClient = Mock(
            return_value=Mock(get_or_create_collection=Mock(return_value=self.collection))
        )
        transformers = ModuleType("sentence_transformers")
        self.model = transformers.SentenceTransformer = Mock()
        spec = importlib.util.spec_from_file_location(
            "vector_store_under_test", Path(__file__).resolve().parents[1] / "vector_store.py"
        )
        self.store = importlib.util.module_from_spec(spec)
        self.stubs = patch.dict(sys.modules, {"chromadb": chroma, "sentence_transformers": transformers})
        self.stubs.start()
        self.addCleanup(self.stubs.stop)
        spec.loader.exec_module(self.store)

    def test_empty_queries_do_not_load_model(self):
        self.collection.count.return_value = 0
        self.model.assert_not_called()
        self.assertEqual(self.store.query("hi"), [])
        self.model.assert_not_called()
        self.collection.query.assert_not_called()

    def test_queries_use_only_available_results(self):
        self.collection.count.return_value = 1
        self.model.return_value.encode.return_value.tolist.return_value = [[0.5]]
        self.collection.query.return_value = {
            "documents": [["Shipping policy"]],
            "metadatas": [[{"url": "https://example.org/help", "title": "Shipping"}]],
            "distances": [[0.12]],
        }
        self.assertEqual(self.store.query("shipping", k=4), [
            {"text": "Shipping policy", "url": "https://example.org/help", "title": "Shipping", "distance": 0.12}
        ])
        self.collection.query.assert_called_once_with(query_embeddings=[[0.5]], n_results=1)
        self.model.assert_called_once()
