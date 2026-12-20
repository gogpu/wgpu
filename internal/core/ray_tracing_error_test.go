package core

import (
	"errors"
	"fmt"
	"strings"
	"testing"
)

func TestRayTracingErrors(t *testing.T) {
	halErr := errors.New("out of memory")
	cases := []struct {
		err       error
		wantText  string
		wantUnwrp error
	}{
		{&CreateBlasError{Kind: CreateBlasErrorHAL, Label: "scene", Message: "m", HALError: halErr}, `create BLAS "scene": m`, halErr},
		{&CreateBlasError{Message: "m"}, `create BLAS "` + unnamedLabel + `": m`, nil},
		{&CreateTlasError{Kind: CreateTlasErrorHAL, Label: "top", Message: "m", HALError: halErr}, `create TLAS "top": m`, halErr},
		{&CreateTlasError{Message: "m"}, `create TLAS "` + unnamedLabel + `": m`, nil},
		{&BuildAccelerationStructureError{Kind: BuildASErrorHAL, Message: "m", HALError: halErr}, "build acceleration structures: m", halErr},
		{&ValidateAsActionsError{Message: "m"}, "acceleration structure validation: m", nil},
	}
	for _, tc := range cases {
		if got := tc.err.Error(); got != tc.wantText {
			t.Errorf("Error() = %q, want %q", got, tc.wantText)
		}
		if got := errors.Unwrap(tc.err); got != tc.wantUnwrp { //nolint:errorlint // identity of the wrapped error
			t.Errorf("%T Unwrap() = %v, want %v", tc.err, got, tc.wantUnwrp)
		}
		if !IsRayTracingError(fmt.Errorf("wrapped: %w", tc.err)) {
			t.Errorf("IsRayTracingError(%T) = false", tc.err)
		}
	}
	if IsRayTracingError(halErr) || IsRayTracingError(nil) {
		t.Error("IsRayTracingError is true for a non ray tracing error")
	}
	if !strings.Contains(newBuildASError(BuildASErrorGeometryKind, "x %d", 1).Error(), "x 1") {
		t.Error("newBuildASError does not format its message")
	}
}
