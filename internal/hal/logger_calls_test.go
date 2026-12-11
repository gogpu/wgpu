//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package hal

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// globalLoggerFuncs are the log/slog functions that write through
// slog.Default() instead of the logger given to SetLogger.
var globalLoggerFuncs = map[string]bool{
	"Debug": true, "DebugContext": true,
	"Info": true, "InfoContext": true,
	"Warn": true, "WarnContext": true,
	"Error": true, "ErrorContext": true,
	"Log": true, "LogAttrs": true,
	"Default": true,
}

// TestNoGlobalSlogCalls keeps every log call of the library on Logger():
// SetLogger documents that wgpu is silent by default and that its logger
// configures all logging, which a call through slog.Default() bypasses
// (#474). It scans the non-test Go files of the library: the root package,
// hal/, internal/ and wgputest/. Commands and examples are programs and may
// log as they like.
func TestNoGlobalSlogCalls(t *testing.T) {
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	var files []string
	rootFiles, err := filepath.Glob(filepath.Join(root, "*.go"))
	if err != nil {
		t.Fatal(err)
	}
	files = append(files, rootFiles...)
	for _, dir := range []string{"hal", "internal", "wgputest"} {
		err = filepath.WalkDir(filepath.Join(root, dir), func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() && d.Name() == "testdata" {
				return filepath.SkipDir
			}
			if !d.IsDir() && strings.HasSuffix(path, ".go") {
				files = append(files, path)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}

	fset := token.NewFileSet()
	for _, path := range files {
		if strings.HasSuffix(path, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(fset, path, nil, parser.SkipObjectResolution)
		if err != nil {
			t.Fatalf("parse %s: %v", path, err)
		}
		name := slogImportName(file)
		if name == "" {
			continue
		}
		ast.Inspect(file, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			if pkg, ok := sel.X.(*ast.Ident); ok && pkg.Name == name && globalLoggerFuncs[sel.Sel.Name] {
				rel, _ := filepath.Rel(root, fset.Position(call.Pos()).Filename)
				t.Errorf("%s:%d: slog.%s logs through slog.Default(); use hal.Logger()",
					filepath.ToSlash(rel), fset.Position(call.Pos()).Line, sel.Sel.Name)
			}
			return true
		})
	}
}

// slogImportName returns the name under which file imports log/slog, or ""
// if it does not.
func slogImportName(file *ast.File) string {
	for _, imp := range file.Imports {
		if path, _ := strconv.Unquote(imp.Path.Value); path != "log/slog" {
			continue
		}
		if imp.Name != nil {
			return imp.Name.Name
		}
		return "slog"
	}
	return ""
}
