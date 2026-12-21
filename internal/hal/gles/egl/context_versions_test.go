//go:build linux && !(js && wasm)

package egl

import (
	"reflect"
	"testing"
)

func TestContextVersions(t *testing.T) {
	tests := []struct {
		name string
		cfg  ContextConfig
		want [][2]int
	}{
		{"core 3.3 tries newer first", ContextConfig{GLVersionMajor: 3, GLVersionMinor: 3, CoreProfile: true},
			[][2]int{{4, 6}, {4, 5}, {4, 3}, {3, 3}}},
		{"core 4.5 tries only 4.6 first", ContextConfig{GLVersionMajor: 4, GLVersionMinor: 5, CoreProfile: true},
			[][2]int{{4, 6}, {4, 5}}},
		{"core 4.6 as configured", ContextConfig{GLVersionMajor: 4, GLVersionMinor: 6, CoreProfile: true},
			[][2]int{{4, 6}}},
		{"GLES as configured", ContextConfig{GLVersionMajor: 3, GLVersionMinor: 0, GLES: true},
			[][2]int{{3, 0}}},
		{"compatibility as configured", ContextConfig{GLVersionMajor: 3, GLVersionMinor: 3},
			[][2]int{{3, 3}}},
	}
	for _, tt := range tests {
		if got := contextVersions(tt.cfg); !reflect.DeepEqual(got, tt.want) {
			t.Errorf("%s: contextVersions = %v, want %v", tt.name, got, tt.want)
		}
	}
}
