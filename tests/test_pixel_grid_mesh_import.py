# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import sys
import types
import unittest
from unittest.mock import Mock, patch

import torch


class PixelGridMeshImportTest(unittest.TestCase):
    def load_module(
        self, hip: str | None, error: Exception | None = None
    ) -> tuple[types.ModuleType, Mock]:
        spec = importlib.util.find_spec("drtk_import_tests.drtk.pixel_grid_mesh")
        if spec is None or spec.loader is None:
            raise RuntimeError("Missing packaged pixel-grid module source")
        module = importlib.util.module_from_spec(spec)
        loader = Mock(side_effect=error)
        utils = types.ModuleType("drtk.utils")
        utils.__dict__["load_torch_ops"] = loader
        with (
            patch.dict(sys.modules, {"drtk.utils": utils}),
            patch.object(torch.version, "hip", hip),
        ):
            spec.loader.exec_module(module)
        return module, loader

    def test_hip_missing_entry_point_imports(self) -> None:
        module, loader = self.load_module(
            "7.0",
            ImportError("dynamic module does not define PyInit_pixel_grid_mesh_ext"),
        )
        loader.assert_called_once_with("drtk.pixel_grid_mesh_ext")
        self.assertIsNone(module._build)

    def test_cuda_missing_entry_point_raises(self) -> None:
        error = ImportError("dynamic module does not define PyInit_pixel_grid_mesh_ext")
        with self.assertRaises(ImportError) as raised:
            self.load_module(None, error)
        self.assertIs(raised.exception, error)

    def test_hip_unrelated_import_error_raises(self) -> None:
        error = ImportError("undefined symbol: unrelated ABI failure")
        with self.assertRaises(ImportError) as raised:
            self.load_module("7.0", error)
        self.assertIs(raised.exception, error)

    def test_other_exception_raises(self) -> None:
        error = RuntimeError("extension initialization failed")
        with self.assertRaises(RuntimeError) as raised:
            self.load_module("7.0", error)
        self.assertIs(raised.exception, error)

    def test_successful_loader_imports(self) -> None:
        for hip in (None, "7.0"):
            with self.subTest(hip=hip):
                module, loader = self.load_module(hip)
                loader.assert_called_once_with("drtk.pixel_grid_mesh_ext")
                self.assertTrue(callable(module.pixel_grid_mesh))
