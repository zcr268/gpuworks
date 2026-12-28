package api

import (
	"encoding/json"
	"errors"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"gpuworks.ai/gpuworks/internal/server/api/dto"
	"gpuworks.ai/gpuworks/internal/server/auth"
	"gpuworks.ai/gpuworks/internal/server/messages"
	"gpuworks.ai/gpuworks/internal/server/mfa"
	"gpuworks.ai/gpuworks/internal/server/store"
)

const stepUpTTL = 5 * time.Minute

type stepUpRecord struct {
	until    time.Time
	password bool
	totp     bool
}

// stepUpTracker keeps short-lived (5-minute), session-bound step-up
// verifications in memory. Revoking the login session (sign-out or password
// change) invalidates the session ID itself.
type stepUpTracker struct {
	mu      sync.Mutex
	records map[string]stepUpRecord
}

func (s *stepUpTracker) mark(sessionID string, password, totp bool, until time.Time, now time.Time) {
	if sessionID == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.records == nil {
		s.records = map[string]stepUpRecord{}
	}
	if len(s.records) > 256 {
		for k, v := range s.records {
			if !now.Before(v.until) {
				delete(s.records, k)
			}
		}
	}
	prev := s.records[sessionID]
	if now.Before(prev.until) {
		password = password || prev.password
		totp = totp || prev.totp
		if prev.until.After(until) {
			until = prev.until
		}
	}
	s.records[sessionID] = stepUpRecord{until: until, password: password, totp: totp}
}

func (s *stepUpTracker) satisfies(sessionID string, needPassword, needTOTP bool, now time.Time) bool {
	if !needPassword && !needTOTP {
		return true
	}
	if sessionID == "" {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	rec, ok := s.records[sessionID]
	if !ok || !now.Before(rec.until) {
		return false
	}
	if needPassword && !rec.password {
		return false
	}
	if needTOTP && !rec.totp {
		return false
	}
	return true
}

func (a *apiHandlers) stepUpNow() time.Time {
	if a.clock != nil {
		return a.clock().UTC()
	}
	return time.Now().UTC()
}

func stepUpMethodsList(mode string) []string {
	needPassword, needTOTP := store.StepUpModeRequires(mode)
	var out []string
	if needPassword {
		out = append(out, "password")
	}
	if needTOTP {
		out = append(out, "totp")
	}
	return out
}

func (a *apiHandlers) userHasTOTP(r *http.Request, claims auth.Claims) (bool, error) {
	tenant := a.callerTenant(r)
	if tenant == nil {
		return false, nil
	}
	factors, err := tenant.MFAFactors(claims.UserID)
	if err != nil {
		return false, err
	}
	for _, f := range factors {
		if mfa.Method(f.Method) == mfa.MethodTOTP {
			return true, nil
		}
	}
	return false, nil
}

func (a *apiHandlers) userHasLocalPassword(r *http.Request, claims auth.Claims) (bool, error) {
	tenant := a.callerTenant(r)
	if tenant == nil {
		return false, nil
	}
	u, err := tenant.UserByID(claims.UserID)
	if err != nil {
		if errors.Is(err, store.ErrNotFound) {
			return false, nil
		}
		return false, err
	}
	return strings.TrimSpace(u.PasswordHash) != "", nil
}

type stepUpVerifyRequest struct {
	Password string `json:"password,omitempty"`
	TOTPCode string `json:"totp_code,omitempty"`
}

// verifyStepUp verifies the caller's password and/or TOTP code for the active
// login session and grants a 5-minute step-up window on that session.
func (a *apiHandlers) verifyStepUp(w http.ResponseWriter, r *http.Request) {
	if !a.requireManagementOrigin(w, r) {
		return
	}
	claims, ok := a.claimsFromRequest(r)
	if !ok || claims.SessionID == "" {
		writeProductError(w, http.StatusUnauthorized, ErrorAuthenticationRequired, "an interactive login session is required for step-up authentication", nil)
		return
	}
	var req stepUpVerifyRequest
	if !decodeJSONBody(w, r, &req) {
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	policy, err := a.d.Store.ReadSecurityPolicy()
	if err != nil {
		a.securitySettingsReadError(w, err)
		return
	}
	mode := policy.EffectiveStepUpMode()
	needPassword, needTOTP := store.StepUpModeRequires(mode)
	if !needPassword && !needTOTP && strings.TrimSpace(req.Password) != "" {
		needPassword = true
	}

	tenant := a.callerTenant(r)
	now := a.stepUpNow()

	if needPassword {
		hasPassword, err := a.userHasLocalPassword(r, claims)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err)
			return
		}
		if !hasPassword {
			writeProductError(w, http.StatusForbidden, messages.ErrorStepUpPasswordNotSet,
				"step-up authentication requires a local password, which is not set on this account; set a local password or switch step_up_mode to totp",
				map[string]any{"action": "step_up"})
			return
		}
	}

	if needPassword || needTOTP {
		finish, wait := a.loginThrottle.begin(now.UTC(), a.loginClientIP(r), throttledAccount(claims))
		if wait > 0 {
			loginThrottled(w, wait)
			return
		}
		outcome := store.CheckUnchecked
		defer func() { finish(outcome, a.stepUpNow().UTC()) }()

		if needPassword {
			if _, err := tenant.AuthenticateUser(claims.Username, req.Password); err != nil {
				if errors.Is(err, store.ErrNotFound) {
					outcome = store.CheckRefused
					writeProductError(w, http.StatusBadRequest, ErrorCurrentPasswordInvalid, "the current password is wrong", nil)
					return
				}
				a.writeManagementAuthError(w, err)
				return
			}
		}
		if needTOTP {
			if err := tenant.VerifyMFA(claims.UserID, mfa.MethodTOTP, strings.TrimSpace(req.TOTPCode), now); err != nil {
				switch {
				case errors.Is(err, store.ErrMFANotEnrolled):
					writeProductError(w, http.StatusForbidden, messages.ErrorStepUpMFANotEnrolled,
						"step-up authentication requires two-factor authentication (TOTP), which is not enrolled on this account; enroll TOTP under Account → Two-factor authentication first",
						map[string]any{"action": "step_up"})
					return
				case errors.Is(err, store.ErrMFACodeInvalid):
					outcome = store.CheckRefused
					writeProductError(w, http.StatusUnauthorized, ErrorMFACodeInvalid, "the second factor code is wrong", map[string]any{"method": string(mfa.MethodTOTP)})
					return
				case errors.Is(err, store.ErrMFAUnavailable):
					writeUnavailable(w, ErrorMFAUnavailable, "the server cannot check second factors", nil)
					return
				default:
					writeErr(w, http.StatusInternalServerError, err)
					return
				}
			}
		}
		outcome = store.CheckAccepted
	}

	if a.d.Store != nil {
		obj := store.UserAuditObject(&store.User{ID: claims.UserID, TenantID: claimsTenant(claims), Username: claims.Username})
		if err := a.d.Store.AppendAudit(r.Context(), a.audit(r), obj, store.AuditResultOK, ""); err != nil {
			writeErr(w, http.StatusInternalServerError, err)
			return
		}
	}
	until := now.Add(stepUpTTL)
	a.stepUp.mark(claims.SessionID, needPassword, needTOTP, until, now)
	writeJSON(w, http.StatusOK, map[string]any{
		"verified_until": until.UTC().Format(time.RFC3339),
		"ttl_seconds":    int(stepUpTTL.Seconds()),
		"mode":           mode,
	})
}

// requireStepUp enforces the configured step-up policy for a high-risk action.
// When step_up_mode is "off" (default), it immediately returns true.
func (a *apiHandlers) requireStepUp(w http.ResponseWriter, r *http.Request, action string) bool {
	if a.d.Store == nil {
		return true
	}
	policy, err := a.d.Store.ReadSecurityPolicy()
	if err != nil {
		a.securitySettingsReadError(w, err)
		return false
	}
	mode := policy.EffectiveStepUpMode()
	needPassword, needTOTP := store.StepUpModeRequires(mode)
	if !needPassword && !needTOTP {
		return true
	}
	claims, ok := a.claimsFromRequest(r)
	if !ok {
		writeProductError(w, http.StatusUnauthorized, ErrorAuthenticationRequired, "authentication required", nil)
		return false
	}
	if a.stepUp.satisfies(claims.SessionID, needPassword, needTOTP, a.stepUpNow()) {
		return true
	}
	if needPassword && claims.SessionID != "" {
		hasPassword, err := a.userHasLocalPassword(r, claims)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err)
			return false
		}
		if !hasPassword {
			writeProductError(w, http.StatusForbidden, messages.ErrorStepUpPasswordNotSet,
				"step-up policy requires a local password, which is not set on this account; set a local password or use an account with one before performing "+action,
				map[string]any{"action": action})
			return false
		}
	}
	if needTOTP && claims.SessionID != "" {
		enrolled, err := a.userHasTOTP(r, claims)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err)
			return false
		}
		if !enrolled {
			writeProductError(w, http.StatusForbidden, messages.ErrorStepUpMFANotEnrolled,
				"step-up policy requires two-factor authentication (TOTP), which is not enrolled on this account; enroll TOTP under Account → Two-factor authentication before performing "+action,
				map[string]any{"action": action})
			return false
		}
	}
	methods := stepUpMethodsList(mode)
	writeProductError(w, http.StatusForbidden, messages.ErrorStepUpRequired,
		"this high-risk action ("+action+") requires step-up authentication ("+strings.Join(methods, " + ")+"); complete POST /api/v1/auth/step-up from an interactive login session and retry",
		map[string]any{"methods": methods, "action": action})
	return false
}

// applyTerminalStepUpPreflight annotates GET /api/v1/nodes/{uuid}/terminal/settings
// so the console can prompt for step-up authentication before dialing a host
// terminal WebSocket.
func (a *apiHandlers) applyTerminalStepUpPreflight(r *http.Request, out map[string]any) {
	if a.d.Store == nil {
		return
	}
	policy, err := a.d.Store.ReadSecurityPolicy()
	if err != nil {
		return
	}
	mode := policy.EffectiveStepUpMode()
	needPassword, needTOTP := store.StepUpModeRequires(mode)
	if !needPassword && !needTOTP {
		return
	}
	claims, ok := a.claimsFromRequest(r)
	if !ok || a.stepUp.satisfies(claims.SessionID, needPassword, needTOTP, a.stepUpNow()) {
		return
	}
	out["host_step_up_required"] = true
	out["step_up_methods"] = stepUpMethodsList(mode)
	if needTOTP && claims.SessionID != "" {
		if enrolled, err := a.userHasTOTP(r, claims); err == nil && !enrolled {
			out["step_up_mfa_enrolled"] = false
		}
	}
}

// checkSettingStepUp enforces step-up when PUT /api/v1/settings/{key} loosens
// terminal or MCP policy (enabling either); disabling never requires step-up.
func (a *apiHandlers) checkSettingStepUp(w http.ResponseWriter, r *http.Request, key string, body []byte) bool {
	switch key {
	case store.SettingTerminalPolicy.String():
		var next store.TerminalSettings
		if json.Unmarshal(body, &next) == nil && next.Enabled && !a.d.Store.TerminalSettings().Enabled {
			return a.requireStepUp(w, r, "terminal_enable")
		}
	case store.SettingMCPEnabled.String():
		var next bool
		if json.Unmarshal(body, &next) == nil && next {
			raw, _ := a.d.Store.LookupSetting(store.SettingMCPEnabled)
			var prev bool
			_ = json.Unmarshal([]byte(raw), &prev)
			if !prev {
				return a.requireStepUp(w, r, "mcp_enable")
			}
		}
	}
	return true
}

// checkOutboundPolicyStepUp enforces step-up when PUT /api/v1/server/outbound-policy
// disables private-host restriction or adds new private-host allowlist entries.
// Tightening restriction or removing allowlist entries never requires step-up.
func (a *apiHandlers) checkOutboundPolicyStepUp(w http.ResponseWriter, r *http.Request, manager OutboundPolicyManager, update dto.ServerOutboundPolicyUpdate) bool {
	cur, err := manager.OutboundPolicy()
	if err != nil {
		// Let UpdateOutboundPolicy report the read error uniformly.
		return true
	}
	loosening := false
	if cur.RestrictPrivateHosts && update.RestrictPrivateHosts != nil && !*update.RestrictPrivateHosts {
		loosening = true
	}
	if !loosening {
		for _, entry := range update.AllowPrivateHosts {
			trimmed := strings.TrimSpace(entry)
			if trimmed != "" && !slices.Contains(cur.AllowPrivateHosts, trimmed) {
				loosening = true
				break
			}
		}
	}
	if loosening {
		return a.requireStepUp(w, r, "outbound_policy")
	}
	return true
}
