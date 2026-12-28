package api

import (
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"gpuworks.ai/gpuworks/internal/proto"
	"gpuworks.ai/gpuworks/internal/server/auth"
	"gpuworks.ai/gpuworks/internal/server/bus"
	"gpuworks.ai/gpuworks/internal/server/messages"
	"gpuworks.ai/gpuworks/internal/server/mfa"
	"gpuworks.ai/gpuworks/internal/server/store"
	"gpuworks.ai/gpuworks/internal/server/webterm"
	"gpuworks.ai/gpuworks/internal/testenv/memdb"
)

func TestStepUpPasswordPolicyAndCategories(t *testing.T) {
	st, err := store.Open(memdb.DSN(t, ""), bus.New())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	now := time.Date(2026, 12, 28, 12, 0, 0, 0, time.UTC)
	clock := func() time.Time { return now }

	if _, _, _, err := st.EnsureAdmin(store.SystemAudit(store.AuditSourceSeed, "tests.prepare"), "admin", testPassword); err != nil {
		t.Fatal(err)
	}
	node := &store.Node{UUID: "node-su-1", Name: "gpu-su", RuntimeDriver: "docker"}
	if err := st.DB().Create(node).Error; err != nil {
		t.Fatal(err)
	}
	signer, err := auth.NewTokenSigner("step-up-test-signing-key", 24*time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	mgr := webterm.New(st.WebTermRepo())
	router := routerAt(Deps{
		Store:      st,
		AuthSigner: signer,
		NodeCaps: func(string) []string {
			return []string{proto.CapWebterm, proto.CapWebtermPolicy, proto.CapWebtermHost, proto.CapWebtermContainer}
		},
		Terminal: TerminalHooks{
			Sessions: mgr,
			Open: func(string, string, string, uint16, uint16, int) (net.Conn, error) {
				a, b := net.Pipe()
				_ = b.Close()
				return a, nil
			},
		},
	}, clock)

	// Sign in to obtain a real interactive session cookie.
	loginReq := httptest.NewRequest(http.MethodPost, "/api/v1/auth/login", strings.NewReader(`{"username":"admin","password":"`+testPassword+`"}`))
	loginRec := httptest.NewRecorder()
	router.ServeHTTP(loginRec, loginReq)
	if loginRec.Code != http.StatusOK {
		t.Fatalf("login = %d %s", loginRec.Code, loginRec.Body.String())
	}
	cookies := loginRec.Result().Cookies()
	if len(cookies) == 0 {
		t.Fatal("expected session cookie")
	}
	do := func(method, path, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, path, strings.NewReader(body))
		for _, c := range cookies {
			req.AddCookie(c)
		}
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	// Tightening step_up_mode from off -> password requires no step-up.
	if rec := do(http.MethodPatch, "/api/v1/security/settings", `{"step_up_mode":"password"}`); rec.Code != http.StatusOK {
		t.Fatalf("enable step_up_mode=password: %d %s", rec.Code, rec.Body.String())
	}

	// 1. Loosening security switch requires step-up.
	rec := do(http.MethodPatch, "/api/v1/security/settings", `{"inference_open_access":true}`)
	if rec.Code != http.StatusForbidden || !strings.Contains(rec.Body.String(), messages.ErrorStepUpRequired) {
		t.Fatalf("loosen inference_open_access = %d %s, want 403 STEP_UP_REQUIRED", rec.Code, rec.Body.String())
	}
	// Tightening (or no-op false) requires NO step-up.
	if rec := do(http.MethodPatch, "/api/v1/security/settings", `{"inference_open_access":false}`); rec.Code != http.StatusOK {
		t.Fatalf("tighten inference_open_access = %d %s, want 200", rec.Code, rec.Body.String())
	}

	// 2. Disabling Web Terminal requires NO step-up; re-enabling DOES require step-up.
	if rec := do(http.MethodPut, "/api/v1/settings/terminal", `{"enabled":false}`); rec.Code != http.StatusOK {
		t.Fatalf("disable terminal = %d %s, want 200", rec.Code, rec.Body.String())
	}
	rec = do(http.MethodPut, "/api/v1/settings/terminal", `{"enabled":true}`)
	if rec.Code != http.StatusForbidden || !strings.Contains(rec.Body.String(), messages.ErrorStepUpRequired) {
		t.Fatalf("re-enable terminal = %d %s, want 403 STEP_UP_REQUIRED", rec.Code, rec.Body.String())
	}

	// 3. Read platform token needs NO step-up; write platform token DOES.
	if rec := do(http.MethodPost, "/api/v1/platform-tokens", `{"name":"ci-read","scope":"read"}`); rec.Code != http.StatusCreated {
		t.Fatalf("create read token = %d %s, want 201", rec.Code, rec.Body.String())
	}
	rec = do(http.MethodPost, "/api/v1/platform-tokens", `{"name":"ci-write","scope":"write"}`)
	if rec.Code != http.StatusForbidden || !strings.Contains(rec.Body.String(), messages.ErrorStepUpRequired) {
		t.Fatalf("create write token = %d %s, want 403 STEP_UP_REQUIRED", rec.Code, rec.Body.String())
	}

	// 4. SSH key rotate requires step-up.
	rec = do(http.MethodPost, "/api/v1/ssh-key/rotate", `{}`)
	if rec.Code != http.StatusForbidden || !strings.Contains(rec.Body.String(), messages.ErrorStepUpRequired) {
		t.Fatalf("rotate ssh key = %d %s, want 403 STEP_UP_REQUIRED", rec.Code, rec.Body.String())
	}

	// 5. Host terminal requires step-up; preflight announces host_step_up_required.
	_ = st.SetSetting(store.SettingTerminalPolicy, `{"enabled":true}`)
	rec = do(http.MethodGet, "/api/v1/nodes/"+node.UUID+"/terminal/settings", "")
	var pf map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &pf); err != nil {
		t.Fatal(err)
	}
	if pf["host_step_up_required"] != true {
		t.Fatalf("preflight = %+v, want host_step_up_required=true", pf)
	}
	rec = do(http.MethodGet, "/api/v1/nodes/"+node.UUID+"/terminal?target=host", "")
	if rec.Code != http.StatusForbidden || !strings.Contains(rec.Body.String(), messages.ErrorStepUpRequired) {
		t.Fatalf("host terminal = %d %s, want 403 STEP_UP_REQUIRED", rec.Code, rec.Body.String())
	}

	// 6. Wrong password fails step-up.
	rec = do(http.MethodPost, "/api/v1/auth/step-up", `{"password":"wrong-password"}`)
	if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), ErrorCurrentPasswordInvalid) {
		t.Fatalf("wrong step-up password = %d %s", rec.Code, rec.Body.String())
	}

	// 7. Correct password grants 5-minute step-up window; all gated actions now pass.
	rec = do(http.MethodPost, "/api/v1/auth/step-up", `{"password":"`+testPassword+`"}`)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"ttl_seconds":300`) {
		t.Fatalf("step-up verify = %d %s", rec.Code, rec.Body.String())
	}
	if rec := do(http.MethodPatch, "/api/v1/security/settings", `{"inference_open_access":true}`); rec.Code != http.StatusOK {
		t.Fatalf("loosen after step-up = %d %s, want 200", rec.Code, rec.Body.String())
	}
	if rec := do(http.MethodPost, "/api/v1/platform-tokens", `{"name":"ci-write","scope":"write"}`); rec.Code != http.StatusCreated {
		t.Fatalf("create write token after step-up = %d %s, want 201", rec.Code, rec.Body.String())
	}

	// 8. After 5 minutes expire, loosening step_up_mode back to off is blocked again.
	now = now.Add(6 * time.Minute)
	rec = do(http.MethodPatch, "/api/v1/security/settings", `{"step_up_mode":"off"}`)
	if rec.Code != http.StatusForbidden || !strings.Contains(rec.Body.String(), messages.ErrorStepUpRequired) {
		t.Fatalf("loosen step_up_mode after expiry = %d %s, want 403 STEP_UP_REQUIRED", rec.Code, rec.Body.String())
	}
}

func TestStepUpTOTPPreventsSelfLockoutAndVerifiesCode(t *testing.T) {
	st, err := store.Open(memdb.DSN(t, ""), bus.New())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	now := time.Date(2026, 12, 28, 12, 0, 0, 0, time.UTC)
	clock := func() time.Time { return now }

	if _, _, _, err := st.EnsureAdmin(store.SystemAudit(store.AuditSourceSeed, "tests.prepare"), "admin", testPassword); err != nil {
		t.Fatal(err)
	}
	adminUser, err := st.InTenant(store.DefaultTenantID).AuthenticateUser("admin", testPassword)
	if err != nil {
		t.Fatal(err)
	}
	box, err := auth.NewSecretbox("step-up-totp-master-secret")
	if err != nil {
		t.Fatal(err)
	}
	st.SetSecretbox(box)
	signer, err := auth.NewTokenSigner("step-up-totp-test-signing-key", 24*time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	router := routerAt(Deps{Store: st, AuthSigner: signer}, clock)

	loginReq := httptest.NewRequest(http.MethodPost, "/api/v1/auth/login", strings.NewReader(`{"username":"admin","password":"`+testPassword+`"}`))
	loginRec := httptest.NewRecorder()
	router.ServeHTTP(loginRec, loginReq)
	if loginRec.Code != http.StatusOK {
		t.Fatalf("login = %d %s", loginRec.Code, loginRec.Body.String())
	}
	cookies := loginRec.Result().Cookies()
	do := func(method, path, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, path, strings.NewReader(body))
		for _, c := range cookies {
			req.AddCookie(c)
		}
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	// Enabling totp step-up before enrolling TOTP is refused so the admin cannot lock themselves out.
	rec := do(http.MethodPatch, "/api/v1/security/settings", `{"step_up_mode":"password_and_totp"}`)
	if rec.Code != http.StatusForbidden || !strings.Contains(rec.Body.String(), messages.ErrorStepUpMFANotEnrolled) {
		t.Fatalf("enable totp without enrollment = %d %s, want 403 STEP_UP_MFA_NOT_ENROLLED", rec.Code, rec.Body.String())
	}

	// Enroll TOTP on admin account.
	tenant := st.InTenant(store.DefaultTenantID)
	e, err := tenant.BeginTOTPEnrollment(adminUser.ID, now)
	if err != nil {
		t.Fatal(err)
	}
	initCode, err := mfa.TOTPCode(e.Secret, mfa.TOTPStep(now))
	if err != nil {
		t.Fatal(err)
	}
	if err := tenant.EnableTOTP(store.SystemAudit(store.AuditSourceSeed, "test"), adminUser.ID, e.Token, initCode, now); err != nil {
		t.Fatal(err)
	}

	// Now enabling password_and_totp succeeds.
	if rec := do(http.MethodPatch, "/api/v1/security/settings", `{"step_up_mode":"password_and_totp"}`); rec.Code != http.StatusOK {
		t.Fatalf("enable password_and_totp = %d %s", rec.Code, rec.Body.String())
	}

	// Advance one TOTP step so code is fresh.
	now = now.Add(35 * time.Second)
	freshCode, err := mfa.TOTPCode(e.Secret, mfa.TOTPStep(now))
	if err != nil {
		t.Fatal(err)
	}

	// Wrong TOTP fails.
	rec = do(http.MethodPost, "/api/v1/auth/step-up", `{"password":"`+testPassword+`","totp_code":"000000"}`)
	if rec.Code != http.StatusUnauthorized || !strings.Contains(rec.Body.String(), ErrorMFACodeInvalid) {
		t.Fatalf("wrong totp = %d %s", rec.Code, rec.Body.String())
	}

	// Right password + TOTP succeeds and unlocks high-risk action.
	rec = do(http.MethodPost, "/api/v1/auth/step-up", `{"password":"`+testPassword+`","totp_code":"`+freshCode+`"}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("step-up password+totp = %d %s", rec.Code, rec.Body.String())
	}
	if rec := do(http.MethodPatch, "/api/v1/security/settings", `{"playground_preview_network":true}`); rec.Code != http.StatusOK {
		t.Fatalf("loosen after password+totp step-up = %d %s", rec.Code, rec.Body.String())
	}
}

func TestStepUpPasswordModePreventsPasswordlessAdminSelfLockout(t *testing.T) {
	st, err := store.Open(memdb.DSN(t, ""), bus.New())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	signer, err := auth.NewTokenSigner("step-up-sso-admin-key", 24*time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	ssoAdmin := store.User{TenantID: store.DefaultTenantID, Username: "sso-admin", Role: auth.RoleAdmin, PasswordHash: ""}
	if err := st.DB().Create(&ssoAdmin).Error; err != nil {
		t.Fatal(err)
	}
	sessToken, err := managementSessionTestToken(t, st, signer, auth.Claims{UserID: ssoAdmin.ID, Username: ssoAdmin.Username, Role: auth.RoleAdmin})
	if err != nil {
		t.Fatal(err)
	}
	router := Router(Deps{Store: st, AuthSigner: signer})
	for _, mode := range []string{"password", "password_and_totp"} {
		req := httptest.NewRequest(http.MethodPatch, "/api/v1/security/settings", strings.NewReader(`{"step_up_mode":"`+mode+`"}`))
		req.Header.Set("Authorization", "Bearer "+sessToken)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden || !strings.Contains(rec.Body.String(), messages.ErrorStepUpPasswordNotSet) {
			t.Fatalf("passwordless admin enabling %s = %d %s, want 403 STEP_UP_PASSWORD_NOT_SET", mode, rec.Code, rec.Body.String())
		}
	}
}
