package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"path"
	"strings"
	"time"

	"gpuworks.ai/gpuworks/internal/server/distribution"
)

var signedReleaseBinaries = map[string]bool{
	"gpuworks":        true,
	"gpuworks-dqlite": true,
}

// embedReleaseSignature adds a signed RELEASE.sig member to a release .tar.gz
// archive, covering every packaged executable (gpuworks and optional
// gpuworks-dqlite). Non-gzip placeholder bytes used by fixture tests are
// returned unchanged.
func embedReleaseSignature(raw []byte, releaseID, edition, goos, goarch, keyID string, key ed25519.PrivateKey, modTime time.Time) ([]byte, error) {
	if len(raw) < 2 || raw[0] != 0x1f || raw[1] != 0x8b {
		return raw, nil
	}
	gz, err := gzip.NewReader(bytes.NewReader(raw))
	if err != nil {
		return nil, fmt.Errorf("read release archive gzip: %w", err)
	}
	defer gz.Close()

	type member struct {
		hdr  tar.Header
		body []byte
	}
	var members []member
	files := map[string]string{}
	rootPrefix := ""
	tr := tar.NewReader(gz)
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("read release archive tar: %w", err)
		}
		var body []byte
		if hdr.Typeflag == tar.TypeReg {
			body, err = io.ReadAll(tr)
			if err != nil {
				return nil, fmt.Errorf("read %s from release archive: %w", hdr.Name, err)
			}
			base := path.Base(hdr.Name)
			if base == distribution.ReleaseSignatureFile {
				continue
			}
			if signedReleaseBinaries[base] {
				sum := sha256.Sum256(body)
				files[base] = hex.EncodeToString(sum[:])
				if dir := path.Dir(strings.TrimPrefix(hdr.Name, "./")); dir != "." && dir != "" && rootPrefix == "" {
					rootPrefix = dir
				}
			}
		}
		members = append(members, member{hdr: *hdr, body: body})
	}
	if files["gpuworks"] == "" {
		// Fixture tar archives without a gpuworks binary stay untouched.
		return raw, nil
	}
	sigBytes, err := distribution.SealReleaseSignature(distribution.ReleaseSignature{
		Schema:    distribution.ReleaseSignatureSchema,
		ReleaseID: releaseID,
		Edition:   edition,
		OS:        goos,
		Arch:      goarch,
		Files:     files,
	}, keyID, key)
	if err != nil {
		return nil, fmt.Errorf("sign release archive: %w", err)
	}
	sigPath := distribution.ReleaseSignatureFile
	if rootPrefix != "" {
		sigPath = path.Join(rootPrefix, distribution.ReleaseSignatureFile)
	}
	var out bytes.Buffer
	gw := gzip.NewWriter(&out)
	tw := tar.NewWriter(gw)
	for _, m := range members {
		hdr := m.hdr
		if err := tw.WriteHeader(&hdr); err != nil {
			return nil, err
		}
		if hdr.Typeflag == tar.TypeReg && len(m.body) > 0 {
			if _, err := tw.Write(m.body); err != nil {
				return nil, err
			}
		}
	}
	if modTime.IsZero() {
		modTime = time.Unix(0, 0).UTC()
	}
	if err := tw.WriteHeader(&tar.Header{
		Name:     sigPath,
		Mode:     0o644,
		Size:     int64(len(sigBytes)),
		ModTime:  modTime,
		Typeflag: tar.TypeReg,
	}); err != nil {
		return nil, err
	}
	if _, err := tw.Write(sigBytes); err != nil {
		return nil, err
	}
	if err := tw.Close(); err != nil {
		return nil, err
	}
	if err := gw.Close(); err != nil {
		return nil, err
	}
	return out.Bytes(), nil
}
