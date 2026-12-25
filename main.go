package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"html"
	"io"
	"log"
	"mime/multipart"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

type Config struct {
	BotToken      string
	GeminiAPIKey  string
	GeminiModel   string
	ImageModel    string
	ImagenModel   string
	AdminID       int64
	WebhookURL    string
	WebhookSecret string
	Port          string
}

type Turn struct {
	Role string `json:"role"`
	Text string `json:"text"`
}

type UserState struct {
	Mode      string `json:"mode"`
	Requests  int64  `json:"requests"`
	LastSeen  string `json:"last_seen"`
	Username  string `json:"username,omitempty"`
}

type Store struct {
	mu      sync.RWMutex
	path    string
	Allowed map[int64]bool       `json:"allowed"`
	Users   map[int64]*UserState `json:"users"`
	History map[int64][]Turn     `json:"-"`
	Buckets map[int64][]time.Time `json:"-"`
}

func loadStore(path string) *Store {
	s := &Store{
		path:    path,
		Allowed: map[int64]bool{},
		Users:   map[int64]*UserState{},
		History: map[int64][]Turn{},
		Buckets: map[int64][]time.Time{},
	}
	if data, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(data, s)
	}
	if s.Allowed == nil {
		s.Allowed = map[int64]bool{}
	}
	if s.Users == nil {
		s.Users = map[int64]*UserState{}
	}
	return s
}

func (s *Store) saveLocked() {
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return
	}
	dir := filepath.Dir(s.path)
	if dir != "." && dir != "" {
		_ = os.MkdirAll(dir, 0755)
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, data, 0600); err == nil {
		_ = os.Rename(tmp, s.path)
	}
}

func (s *Store) ensureUserLocked(userID int64, username string) *UserState {
	u, ok := s.Users[userID]
	if !ok {
		u = &UserState{Mode: "fast"}
		s.Users[userID] = u
	}
	if username != "" {
		u.Username = username
	}
	u.LastSeen = time.Now().UTC().Format(time.RFC3339)
	return u
}

func (s *Store) touchUser(userID int64, username string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.ensureUserLocked(userID, username)
	s.saveLocked()
}

func (s *Store) incRequests(userID int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	u := s.ensureUserLocked(userID, "")
	u.Requests++
	s.saveLocked()
}

func (s *Store) isAllowed(userID, adminID int64) bool {
	if adminID != 0 && userID == adminID {
		return true
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.Allowed[userID]
}

func (s *Store) setAllowed(userID int64, allow bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Allowed[userID] = allow
	s.saveLocked()
}

func (s *Store) getMode(userID int64) string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if u, ok := s.Users[userID]; ok && u.Mode != "" {
		return u.Mode
	}
	return "fast"
}

func (s *Store) setMode(userID int64, mode string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	u := s.ensureUserLocked(userID, "")
	u.Mode = mode
	s.saveLocked()
}

func (s *Store) clearHistory(userID int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.History, userID)
}

func (s *Store) allowRate(userID int64, limit int, window time.Duration) bool {
	now := time.Now()
	cutoff := now.Add(-window)
	s.mu.Lock()
	defer s.mu.Unlock()
	list := s.Buckets[userID]
	kept := list[:0]
	for _, t := range list {
		if t.After(cutoff) {
			kept = append(kept, t)
		}
	}
	if len(kept) >= limit {
		s.Buckets[userID] = kept
		return false
	}
	s.Buckets[userID] = append(kept, now)
	return true
}

func (s *Store) allUserIDs() []int64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	set := map[int64]struct{}{}
	for id, ok := range s.Allowed {
		if ok {
			set[id] = struct{}{}
		}
	}
	for id := range s.Users {
		set[id] = struct{}{}
	}
	ids := make([]int64, 0, len(set))
	for id := range set {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	return ids
}

var (
	codeBlockRe  = regexp.MustCompile("(?s)```([a-zA-Z0-9_-]*)\\n?(.*?)```")
	inlineCodeRe = regexp.MustCompile("`([^`]+)`")
	boldRe       = regexp.MustCompile(`\*\*(.+?)\*\*`)
	italicRe     = regexp.MustCompile(`(^|[^*])\*([^*]+)\*([^*]|$)`)
	aspectRe     = regexp.MustCompile(`--(1:1|16:9|9:16|3:4|4:3)`)
)

func mdToTelegramHTML(text string) string {
	var blocks []string
	out := codeBlockRe.ReplaceAllStringFunc(text, func(m string) string {
		sub := codeBlockRe.FindStringSubmatch(m)
		lang := strings.TrimSpace(sub[1])
		body := html.EscapeString(strings.TrimSpace(sub[2]))
		idx := len(blocks)
		if lang != "" {
			blocks = append(blocks, fmt.Sprintf("<pre><code class=\"language-%s\">%s</code></pre>", html.EscapeString(lang), body))
		} else {
			blocks = append(blocks, fmt.Sprintf("<pre><code>%s</code></pre>", body))
		}
		return fmt.Sprintf("@@CB%d@@", idx)
	})
	out = html.EscapeString(out)
	out = boldRe.ReplaceAllString(out, "<b>$1</b>")
	out = italicRe.ReplaceAllString(out, "${1}<i>$2</i>${3}")
	out = inlineCodeRe.ReplaceAllString(out, "<code>$1</code>")
	for i, b := range blocks {
		out = strings.ReplaceAll(out, fmt.Sprintf("@@CB%d@@", i), b)
	}
	return out
}

func splitText(s string, maxLen int) []string {
	if len(s) <= maxLen {
		return []string{s}
	}
	var out []string
	for len(s) > 0 {
		if len(s) <= maxLen {
			out = append(out, s)
			break
		}
		cut := strings.LastIndex(s[:maxLen], "\n")
		if cut < maxLen/2 {
			cut = maxLen
		}
		out = append(out, s[:cut])
		s = strings.TrimLeft(s[cut:], "\n")
	}
	return out
}

func systemPromptForMode(mode string) string {
	switch mode {
	case "code":
		return "You are NEXORA AI in Code mode. Deliver clean, idiomatic, production-ready code, exact CLI commands, edge cases, and concise explanations."
	case "debate":
		return "You are NEXORA AI in Debate mode. Give sharp, structured pros/cons, steelman counterpoints, and a decisive verdict."
	case "deep":
		return "You are NEXORA AI in Deep mode. Provide thorough step-by-step analysis, architecture trade-offs, and verified reasoning."
	case "translate":
		return "You are NEXORA AI in Translate mode. Translate accurately while preserving tone, idioms, and formatting. If target language isn't specified, translate Uzbek<->English/Russian cleanly."
	case "explain":
		return "You are NEXORA AI in Explain mode. Explain complex topics simply with clear analogies, bullet points, and a short summary."
	default:
		return "You are NEXORA AI, a fast, smart, modern multilingual AI assistant. Reply naturally in the user's language."
	}
}

func tgAPIRequest(botToken, method string, payload any) ([]byte, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	url := fmt.Sprintf("https://api.telegram.org/bot%s/%s", botToken, method)
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{Timeout: 45 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 300 {
		return nil, fmt.Errorf("tg %s %d: %s", method, resp.StatusCode, string(raw))
	}
	return raw, nil
}

func sendChatAction(botToken string, chatID int64, action string) {
	_, _ = tgAPIRequest(botToken, "sendChatAction", map[string]any{
		"chat_id": chatID,
		"action":  action,
	})
}

func sendMessage(botToken string, chatID int64, text string, markup any) {
	if strings.TrimSpace(text) == "" {
		return
	}
	chunks := splitText(text, 3800)
	for i, ch := range chunks {
		payload := map[string]any{
			"chat_id":    chatID,
			"text":       mdToTelegramHTML(ch),
			"parse_mode": "HTML",
		}
		if i == 0 && markup != nil {
			payload["reply_markup"] = markup
		}
		if _, err := tgAPIRequest(botToken, "sendMessage", payload); err != nil {
			fallback := map[string]any{
				"chat_id": chatID,
				"text":    ch,
			}
			if i == 0 && markup != nil {
				fallback["reply_markup"] = markup
			}
			_, _ = tgAPIRequest(botToken, "sendMessage", fallback)
		}
	}
}

func sendPhotoBytes(botToken string, chatID int64, imgBytes []byte, caption string) error {
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	_ = mw.WriteField("chat_id", strconv.FormatInt(chatID, 10))
	if caption != "" {
		if len(caption) > 900 {
			caption = caption[:900]
		}
		_ = mw.WriteField("caption", caption)
	}
	part, err := mw.CreateFormFile("photo", "nexora.png")
	if err != nil {
		return err
	}
	if _, err := part.Write(imgBytes); err != nil {
		return err
	}
	_ = mw.Close()

	url := fmt.Sprintf("https://api.telegram.org/bot%s/sendPhoto", botToken)
	req, err := http.NewRequest(http.MethodPost, url, &buf)
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	client := &http.Client{Timeout: 60 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 {
		b, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("sendPhoto %d: %s", resp.StatusCode, string(b))
	}
	return nil
}

func answerCallback(botToken, cbID, text string) {
	_, _ = tgAPIRequest(botToken, "answerCallbackQuery", map[string]any{
		"callback_query_id": cbID,
		"text":              text,
	})
}

func downloadTelegramFile(botToken, fileID string) ([]byte, error) {
	infoURL := fmt.Sprintf("https://api.telegram.org/bot%s/getFile?file_id=%s", botToken, fileID)
	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Get(infoURL)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var parsed struct {
		OK     bool `json:"ok"`
		Result struct {
			FilePath string `json:"file_path"`
			FileSize int64  `json:"file_size"`
		} `json:"result"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil || !parsed.OK {
		return nil, errors.New("getFile failed")
	}
	if parsed.Result.FileSize > 18*1024*1024 {
		return nil, errors.New("fayl 18MB dan katta")
	}
	fileURL := fmt.Sprintf("https://api.telegram.org/file/bot%s/%s", botToken, parsed.Result.FilePath)
	fResp, err := client.Get(fileURL)
	if err != nil {
		return nil, err
	}
	defer fResp.Body.Close()
	return io.ReadAll(fResp.Body)
}

func geminiGenerate(cfg Config, model string, systemPrompt string, history []Turn, parts []map[string]any, aspectRatio string) (string, []byte, error) {
	contents := make([]map[string]any, 0, len(history)+1)
	for _, t := range history {
		contents = append(contents, map[string]any{
			"role":  t.Role,
			"parts": []map[string]any{{"text": t.Text}},
		})
	}
	contents = append(contents, map[string]any{
		"role":  "user",
		"parts": parts,
	})

	payload := map[string]any{
		"contents": contents,
	}
	if systemPrompt != "" {
		payload["system_instruction"] = map[string]any{
			"parts": []map[string]any{{"text": systemPrompt}},
		}
	}
	if aspectRatio != "" {
		payload["generationConfig"] = map[string]any{
			"responseModalities": []string{"IMAGE", "TEXT"},
			"imageConfig": map[string]any{
				"aspectRatio": aspectRatio,
			},
		}
	}

	body, _ := json.Marshal(payload)
	url := fmt.Sprintf("https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s", model, cfg.GeminiAPIKey)

	client := &http.Client{Timeout: 90 * time.Second}
	var lastErr error
	for attempt := 0; attempt < 3; attempt++ {
		req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
		if err != nil {
			return "", nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(req)
		if err != nil {
			lastErr = err
			time.Sleep(time.Duration(attempt+1) * time.Second)
			continue
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()

		if resp.StatusCode == 429 || resp.StatusCode >= 500 {
			lastErr = fmt.Errorf("gemini %d: %s", resp.StatusCode, string(raw))
			time.Sleep(time.Duration(attempt+1) * 1500 * time.Millisecond)
			continue
		}
		if resp.StatusCode >= 300 {
			return "", nil, fmt.Errorf("gemini %d: %s", resp.StatusCode, string(raw))
		}

		var parsed struct {
			Candidates []struct {
				Content struct {
					Parts []struct {
						Text       string `json:"text"`
						InlineData *struct {
							MimeType string `json:"mimeType"`
							Data     string `json:"data"`
						} `json:"inlineData"`
					} `json:"parts"`
				} `json:"content"`
			} `json:"candidates"`
		}
		if err := json.Unmarshal(raw, &parsed); err != nil {
			return "", nil, err
		}
		var textBuilder strings.Builder
		var imgBytes []byte
		if len(parsed.Candidates) > 0 {
			for _, p := range parsed.Candidates[0].Content.Parts {
				if p.Text != "" {
					textBuilder.WriteString(p.Text)
				}
				if p.InlineData != nil && p.InlineData.Data != "" && len(imgBytes) == 0 {
					if decoded, err := base64.StdEncoding.DecodeString(p.InlineData.Data); err == nil {
						imgBytes = decoded
					}
				}
			}
		}
		return strings.TrimSpace(textBuilder.String()), imgBytes, nil
	}
	return "", nil, lastErr
}

func imagenPredict(cfg Config, prompt, aspectRatio string) ([]byte, error) {
	if aspectRatio == "" {
		aspectRatio = "1:1"
	}
	payload := map[string]any{
		"instances": []map[string]any{{"prompt": prompt}},
		"parameters": map[string]any{
			"sampleCount": 1,
			"aspectRatio": aspectRatio,
		},
	}
	body, _ := json.Marshal(payload)
	url := fmt.Sprintf("https://generativelanguage.googleapis.com/v1beta/models/%s:predict?key=%s", cfg.ImagenModel, cfg.GeminiAPIKey)
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{Timeout: 90 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode >= 300 {
		return nil, fmt.Errorf("imagen %d: %s", resp.StatusCode, string(raw))
	}
	var parsed struct {
		Predictions []struct {
			BytesBase64Encoded string `json:"bytesBase64Encoded"`
		} `json:"predictions"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil || len(parsed.Predictions) == 0 {
		return nil, errors.New("imagen bo'sh javob qaytardi")
	}
	return base64.StdEncoding.DecodeString(parsed.Predictions[0].BytesBase64Encoded)
}

func modeKeyboard(current string) map[string]any {
	mark := func(label, m string) string {
		if current == m {
			return "✅ " + label
		}
		return label
	}
	return map[string]any{
		"inline_keyboard": [][]map[string]any{
			{
				{"text": mark("Fast", "fast"), "callback_data": "mode:fast"},
				{"text": mark("Code", "code"), "callback_data": "mode:code"},
				{"text": mark("Deep", "deep"), "callback_data": "mode:deep"},
			},
			{
				{"text": mark("Debate", "debate"), "callback_data": "mode:debate"},
				{"text": mark("Translate", "translate"), "callback_data": "mode:translate"},
				{"text": mark("Explain", "explain"), "callback_data": "mode:explain"},
			},
			{
				{"text": "🎨 /img qo'llanma", "callback_data": "img_help"},
				{"text": "🗑 Tarix", "callback_data": "clear_hist"},
			},
		},
	}
}

func registerBotCommands(botToken string) {
	cmds := []map[string]string{
		{"command": "start", "description": "Salomlashish va menyu"},
		{"command": "mode", "description": "Rejim: fast|code|deep|debate|translate|explain"},
		{"command": "img", "description": "Rasm yasash (--16:9, --1:1, --3:4)"},
		{"command": "clear", "description": "Suhbat tarixini tozalash"},
		{"command": "status", "description": "Holat va statistika"},
		{"command": "help", "description": "Barcha buyruqlar"},
	}
	_, _ = tgAPIRequest(botToken, "setMyCommands", map[string]any{"commands": cmds})
}

func setWebhook(cfg Config) {
	if cfg.WebhookURL == "" {
		return
	}
	hook := strings.TrimRight(cfg.WebhookURL, "/") + "/telegram/webhook"
	payload := map[string]any{
		"url":             hook,
		"allowed_updates": []string{"message", "callback_query"},
	}
	if cfg.WebhookSecret != "" {
		payload["secret_token"] = cfg.WebhookSecret
	}
	if _, err := tgAPIRequest(cfg.BotToken, "setWebhook", payload); err != nil {
		log.Println("setWebhook error:", err)
		return
	}
	log.Println("Webhook o'rnatildi:", hook)
}

func isTextLikeDocument(name, mime string) bool {
	if strings.HasPrefix(mime, "text/") || mime == "application/json" || mime == "application/xml" {
		return true
	}
	ext := strings.ToLower(filepath.Ext(name))
	switch ext {
	case ".txt", ".md", ".py", ".go", ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".json", ".yaml", ".yml", ".toml", ".sql", ".sh", ".ps1", ".csv", ".log":
		return true
	default:
		return false
	}
}

func main() {
	adminID, _ := strconv.ParseInt(os.Getenv("ADMIN_ID"), 10, 64)
	port := os.Getenv("PORT")
	if port == "" {
		port = "10000"
	}
	model := os.Getenv("GEMINI_MODEL")
	if model == "" {
		model = "gemini-2.5-flash"
	}
	imgModel := os.Getenv("IMAGE_MODEL")
	if imgModel == "" {
		imgModel = "gemini-2.5-flash-image"
	}
	imagenModel := os.Getenv("IMAGEN_MODEL")
	if imagenModel == "" {
		imagenModel = "imagen-3.0-generate-002"
	}
	storePath := os.Getenv("STORE_PATH")
	if storePath == "" {
		storePath = "allowed.json"
	}

	cfg := Config{
		BotToken:      os.Getenv("BOT_TOKEN"),
		GeminiAPIKey:  os.Getenv("GEMINI_API_KEY"),
		GeminiModel:   model,
		ImageModel:    imgModel,
		ImagenModel:   imagenModel,
		AdminID:       adminID,
		WebhookURL:    os.Getenv("WEBHOOK_URL"),
		WebhookSecret: os.Getenv("WEBHOOK_SECRET"),
		Port:          port,
	}
	if cfg.BotToken == "" || cfg.GeminiAPIKey == "" {
		log.Fatal("BOT_TOKEN yoki GEMINI_API_KEY topilmadi")
	}

	store := loadStore(storePath)
	sem := make(chan struct{}, 6)

	go func() {
		registerBotCommands(cfg.BotToken)
		setWebhook(cfg)
	}()

	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})
	mux.HandleFunc("/stats", func(w http.ResponseWriter, _ *http.Request) {
		store.mu.RLock()
		totalUsers := len(store.Users)
		allowedCount := 0
		for _, ok := range store.Allowed {
			if ok {
				allowedCount++
			}
		}
		store.mu.RUnlock()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status":        "ok",
			"model":         cfg.GeminiModel,
			"image_model":   cfg.ImageModel,
			"tracked_users": totalUsers,
			"allowed_users": allowedCount,
		})
	})

	mux.HandleFunc("/telegram/webhook", func(w http.ResponseWriter, r *http.Request) {
		if cfg.WebhookSecret != "" && r.Header.Get("X-Telegram-Bot-Api-Secret-Token") != cfg.WebhookSecret {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		var upd struct {
			Message *struct {
				Text    string `json:"text"`
				Caption string `json:"caption"`
				Chat    struct {
					ID int64 `json:"id"`
				} `json:"chat"`
				From struct {
					ID        int64  `json:"id"`
					Username  string `json:"username"`
					FirstName string `json:"first_name"`
				} `json:"from"`
				Photo []struct {
					FileID string `json:"file_id"`
				} `json:"photo"`
				Video *struct {
					FileID   string `json:"file_id"`
					MimeType string `json:"mime_type"`
				} `json:"video"`
				Voice *struct {
					FileID   string `json:"file_id"`
					MimeType string `json:"mime_type"`
				} `json:"voice"`
				Audio *struct {
					FileID   string `json:"file_id"`
					MimeType string `json:"mime_type"`
				} `json:"audio"`
				Document *struct {
					FileID   string `json:"file_id"`
					FileName string `json:"file_name"`
					MimeType string `json:"mime_type"`
				} `json:"document"`
			} `json:"message"`
			CallbackQuery *struct {
				ID   string `json:"id"`
				Data string `json:"data"`
				From struct {
					ID int64 `json:"id"`
				} `json:"from"`
				Message *struct {
					Chat struct {
						ID int64 `json:"id"`
					} `json:"chat"`
				} `json:"message"`
			} `json:"callback_query"`
		}
		if err := json.NewDecoder(r.Body).Decode(&upd); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		w.WriteHeader(http.StatusOK)

		if cb := upd.CallbackQuery; cb != nil {
			uid := cb.From.ID
			var chatID int64
			if cb.Message != nil {
				chatID = cb.Message.Chat.ID
			}
			if uid == cfg.AdminID && strings.HasPrefix(cb.Data, "allow:") {
				targetID, err := strconv.ParseInt(strings.TrimPrefix(cb.Data, "allow:"), 10, 64)
				if err == nil {
					store.setAllowed(targetID, true)
					answerCallback(cfg.BotToken, cb.ID, "Tasdiqlandi")
					sendMessage(cfg.BotToken, targetID, "<b>NEXORA AI</b> ruxsati berildi! /start bosing.", nil)
				}
				return
			}
			if uid == cfg.AdminID && strings.HasPrefix(cb.Data, "deny:") {
				targetID, err := strconv.ParseInt(strings.TrimPrefix(cb.Data, "deny:"), 10, 64)
				if err == nil {
					store.setAllowed(targetID, false)
					answerCallback(cfg.BotToken, cb.ID, "Rad etildi")
					sendMessage(cfg.BotToken, targetID, "Ruxsat so'rovi rad etildi.", nil)
				}
				return
			}
			if strings.HasPrefix(cb.Data, "mode:") {
				mode := strings.TrimPrefix(cb.Data, "mode:")
				store.setMode(uid, mode)
				answerCallback(cfg.BotToken, cb.ID, "Rejim: "+mode)
				if chatID != 0 {
					sendMessage(cfg.BotToken, chatID, "Rejim faollashdi: <b>"+mode+"</b>", modeKeyboard(mode))
				}
				return
			}
			if cb.Data == "clear_hist" {
				store.clearHistory(uid)
				answerCallback(cfg.BotToken, cb.ID, "Tarix tozalandi")
				if chatID != 0 {
					sendMessage(cfg.BotToken, chatID, "Suhbat tarixi tozalandi.", nil)
				}
				return
			}
			if cb.Data == "img_help" {
				answerCallback(cfg.BotToken, cb.ID, "/img")
				if chatID != 0 {
					sendMessage(cfg.BotToken, chatID, "<b>Rasm yasash:</b>\n<code>/img --16:9 neon tokyo rain cyberpunk</code>\n<code>/img --1:1 minimalist logo for AI bot</code>", nil)
				}
				return
			}
			return
		}

		msg := upd.Message
		if msg == nil {
			return
		}
		userID := msg.From.ID
		chatID := msg.Chat.ID
		firstName := strings.TrimSpace(msg.From.FirstName)
		if firstName == "" {
			firstName = "do'stim"
		}
		store.touchUser(userID, msg.From.Username)

		text := strings.TrimSpace(msg.Text)
		if text == "" {
			text = strings.TrimSpace(msg.Caption)
		}

		if text == "/start" {
			curMode := store.getMode(userID)
			sendChatAction(cfg.BotToken, chatID, "typing")
			go func() {
				hour := time.Now().Add(5 * time.Hour).Hour() // Asia/Tashkent
				period := "kun"
				switch {
				case hour < 12:
					period = "tong"
				case hour < 18:
					period = "tushlik/kunduz"
				default:
					period = "kech"
				}
				prompt := fmt.Sprintf("Write a short, punchy, friendly %s greeting in Uzbek for %s introducing NEXORA AI (text, code, photo/video/voice/file analysis, and /img generation).", period, firstName)
				greeting, _, err := geminiGenerate(cfg, cfg.GeminiModel, "Be crisp, energetic, and helpful.", nil, []map[string]any{{"text": prompt}}, "")
				if err != nil || greeting == "" {
					greeting = fmt.Sprintf("Salom, <b>%s</b>! Men <b>NEXORA AI</b> — matn, kod, rasm, video, ovoz va fayllarni tahlil qilaman, <code>/img</code> bilan rasm chizaman.", html.EscapeString(firstName))
				}
				sendMessage(cfg.BotToken, chatID, greeting, modeKeyboard(curMode))
			}()
			return
		}

		if text == "/help" {
			help := "<b>NEXORA AI Buyruqlari</b>\n" +
				"• <code>/mode fast|code|deep|debate|translate|explain</code>\n" +
				"• <code>/img [--16:9|--1:1|--3:4] tavsif</code>\n" +
				"• <code>/clear</code> — xotirani tozalash\n" +
				"• <code>/status</code> — rejim va statistika\n" +
				"• Media: rasm, video, ovoz, audio, kod/matn fayl yuboring\n" +
				"• Admin: <code>/users</code>, <code>/allow ID</code>, <code>/revoke ID</code>, <code>/broadcast matn</code>"
			sendMessage(cfg.BotToken, chatID, help, modeKeyboard(store.getMode(userID)))
			return
		}

		if strings.HasPrefix(text, "/mode ") {
			mode := strings.TrimSpace(strings.TrimPrefix(text, "/mode "))
			switch mode {
			case "fast", "code", "deep", "debate", "translate", "explain":
				store.setMode(userID, mode)
				sendMessage(cfg.BotToken, chatID, "Rejim o'zgardi: <b>"+mode+"</b>", modeKeyboard(mode))
			default:
				sendMessage(cfg.BotToken, chatID, "Mavjud rejimlar: <code>fast</code>, <code>code</code>, <code>deep</code>, <code>debate</code>, <code>translate</code>, <code>explain</code>", nil)
			}
			return
		}

		if text == "/clear" {
			store.clearHistory(userID)
			sendMessage(cfg.BotToken, chatID, "Suhbat tarixi tozalandi.", nil)
			return
		}

		if text == "/status" {
			store.mu.RLock()
			u := store.Users[userID]
			histLen := len(store.History[userID])
			store.mu.RUnlock()
			var reqs int64
			if u != nil {
				reqs = u.Requests
			}
			msgText := fmt.Sprintf("<b>Status</b>\n• ID: <code>%d</code>\n• Rejim: <code>%s</code>\n• Xotira: <code>%d</code> turn\n• So'rovlar: <code>%d</code>\n• Model: <code>%s</code>",
				userID, store.getMode(userID), histLen, reqs, cfg.GeminiModel)
			sendMessage(cfg.BotToken, chatID, msgText, nil)
			return
		}

		// Admin commands
		if userID == cfg.AdminID && cfg.AdminID != 0 {
			if text == "/users" {
				ids := store.allUserIDs()
				var b strings.Builder
				b.WriteString("<b>Foydalanuvchilar:</b>\n")
				for _, id := range ids {
					fmt.Fprintf(&b, "• <code>%d</code> (allowed=%v)\n", id, store.isAllowed(id, cfg.AdminID))
				}
				sendMessage(cfg.BotToken, chatID, b.String(), nil)
				return
			}
			if strings.HasPrefix(text, "/allow ") {
				id, err := strconv.ParseInt(strings.TrimSpace(strings.TrimPrefix(text, "/allow ")), 10, 64)
				if err == nil {
					store.setAllowed(id, true)
					sendMessage(cfg.BotToken, chatID, fmt.Sprintf("Tasdiqlandi: <code>%d</code>", id), nil)
				}
				return
			}
			if strings.HasPrefix(text, "/revoke ") {
				id, err := strconv.ParseInt(strings.TrimSpace(strings.TrimPrefix(text, "/revoke ")), 10, 64)
				if err == nil {
					store.setAllowed(id, false)
					sendMessage(cfg.BotToken, chatID, fmt.Sprintf("O'chirildi: <code>%d</code>", id), nil)
				}
				return
			}
			if strings.HasPrefix(text, "/broadcast ") {
				bText := strings.TrimSpace(strings.TrimPrefix(text, "/broadcast "))
				ids := store.allUserIDs()
				go func() {
					sent := 0
					for _, id := range ids {
						if id == cfg.AdminID {
							continue
						}
						sendMessage(cfg.BotToken, id, "<b>E'lon:</b>\n"+bText, nil)
						sent++
					}
					sendMessage(cfg.BotToken, chatID, fmt.Sprintf("Yuborildi: %d ta foydalanuvchiga.", sent), nil)
				}()
				return
			}
		}

		if !store.isAllowed(userID, cfg.AdminID) {
			sendMessage(cfg.BotToken, chatID, "Ruxsat kutilmoqda. Admin tasdiqlashi kerak.", nil)
			if cfg.AdminID != 0 {
				_, _ = tgAPIRequest(cfg.BotToken, "sendMessage", map[string]any{
					"chat_id": cfg.AdminID,
					"text":    fmt.Sprintf("Ruxsat so'rovi: %s (@%s, ID: <code>%d</code>)", html.EscapeString(firstName), html.EscapeString(msg.From.Username), userID),
					"parse_mode": "HTML",
					"reply_markup": map[string]any{
						"inline_keyboard": [][]map[string]any{
							{
								{"text": "✅ Tasdiqlash", "callback_data": fmt.Sprintf("allow:%d", userID)},
								{"text": "❌ Rad etish", "callback_data": fmt.Sprintf("deny:%d", userID)},
							},
						},
					},
				})
			}
			return
		}

		if !store.allowRate(userID, 25, time.Minute) {
			sendMessage(cfg.BotToken, chatID, "Daqiqasiga limit (25 so'rov). Biroz kuting.", nil)
			return
		}

		type mediaInfo struct {
			FileID   string
			MimeType string
			FileName string
			Kind     string
		}
		var media *mediaInfo
		if len(msg.Photo) > 0 {
			media = &mediaInfo{FileID: msg.Photo[len(msg.Photo)-1].FileID, MimeType: "image/jpeg", Kind: "photo"}
		} else if msg.Video != nil {
			mime := msg.Video.MimeType
			if mime == "" {
				mime = "video/mp4"
			}
			media = &mediaInfo{FileID: msg.Video.FileID, MimeType: mime, Kind: "video"}
		} else if msg.Voice != nil {
			mime := msg.Voice.MimeType
			if mime == "" {
				mime = "audio/ogg"
			}
			media = &mediaInfo{FileID: msg.Voice.FileID, MimeType: mime, Kind: "voice"}
		} else if msg.Audio != nil {
			mime := msg.Audio.MimeType
			if mime == "" {
				mime = "audio/mpeg"
			}
			media = &mediaInfo{FileID: msg.Audio.FileID, MimeType: mime, Kind: "audio"}
		} else if msg.Document != nil {
			mime := msg.Document.MimeType
			if mime == "" {
				mime = "application/octet-stream"
			}
			media = &mediaInfo{FileID: msg.Document.FileID, FileName: msg.Document.FileName, MimeType: mime, Kind: "document"}
		}

		if text == "" && media == nil {
			return
		}

		if strings.HasPrefix(text, "/img ") || text == "/img" {
			rawPrompt := strings.TrimSpace(strings.TrimPrefix(text, "/img"))
			if rawPrompt == "" {
				sendMessage(cfg.BotToken, chatID, "Misol: <code>/img --16:9 futuristic fergana valley at sunset</code>", nil)
				return
			}
			aspect := ""
			if m := aspectRe.FindStringSubmatch(rawPrompt); len(m) > 1 {
				aspect = m[1]
				rawPrompt = strings.TrimSpace(aspectRe.ReplaceAllString(rawPrompt, ""))
			}
			go func() {
				sem <- struct{}{}
				defer func() { <-sem }()
				store.incRequests(userID)
				sendChatAction(cfg.BotToken, chatID, "upload_photo")

				txt, imgBytes, err := geminiGenerate(cfg, cfg.ImageModel, "", nil, []map[string]any{{"text": rawPrompt}}, aspect)
				if err != nil || len(imgBytes) == 0 {
					if predBytes, predErr := imagenPredict(cfg, rawPrompt, aspect); predErr == nil && len(predBytes) > 0 {
						imgBytes = predBytes
						err = nil
					} else if err == nil {
						err = predErr
					}
				}
				if err != nil {
					log.Println("img error:", err)
					sendMessage(cfg.BotToken, chatID, "Rasm yasashda xatolik: <code>"+html.EscapeString(err.Error())+"</code>", nil)
					return
				}
				if len(imgBytes) > 0 {
					if err := sendPhotoBytes(cfg.BotToken, chatID, imgBytes, rawPrompt); err != nil {
						sendMessage(cfg.BotToken, chatID, "Rasmni Telegram'ga yuborishda xatolik.", nil)
					}
					return
				}
				if txt == "" {
					txt = "Rasm qaytmadi. IMAGE_MODEL yoki IMAGEN_MODEL ni tekshiring."
				}
				sendMessage(cfg.BotToken, chatID, txt, nil)
			}()
			return
		}

		go func() {
			sem <- struct{}{}
			defer func() { <-sem }()
			store.incRequests(userID)

			action := "typing"
			if media != nil && (media.Kind == "voice" || media.Kind == "audio") {
				action = "record_voice"
			}
			sendChatAction(cfg.BotToken, chatID, action)

			mode := store.getMode(userID)
			store.mu.RLock()
			hist := append([]Turn(nil), store.History[userID]...)
			store.mu.RUnlock()

			var parts []map[string]any
			if media != nil {
				data, err := downloadTelegramFile(cfg.BotToken, media.FileID)
				if err != nil {
					sendMessage(cfg.BotToken, chatID, "Faylni yuklab bo'lmadi: <code>"+html.EscapeString(err.Error())+"</code>", nil)
					return
				}
				if media.Kind == "document" && isTextLikeDocument(media.FileName, media.MimeType) {
					if len(data) > 220_000 {
						data = data[:220_000]
					}
					parts = append(parts, map[string]any{
						"text": fmt.Sprintf("File (%s):\n```\n%s\n```", media.FileName, string(data)),
					})
				} else {
					parts = append(parts, map[string]any{
						"inline_data": map[string]any{
							"mime_type": media.MimeType,
							"data":      base64.StdEncoding.EncodeToString(data),
						},
					})
				}
			}

			promptText := text
			if promptText == "" && media != nil {
				promptText = fmt.Sprintf("Analyze this %s thoroughly and answer in the user's language.", media.Kind)
			}
			parts = append(parts, map[string]any{"text": promptText})

			reply, imgBytes, err := geminiGenerate(cfg, cfg.GeminiModel, systemPromptForMode(mode), hist, parts, "")
			if err != nil {
				log.Println("gemini error:", err)
				sendMessage(cfg.BotToken, chatID, "Xatolik: <code>"+html.EscapeString(err.Error())+"</code>", nil)
				return
			}

			if len(imgBytes) > 0 {
				_ = sendPhotoBytes(cfg.BotToken, chatID, imgBytes, reply)
			}
			if reply != "" {
				store.mu.Lock()
				hist = append(hist, Turn{Role: "user", Text: promptText}, Turn{Role: "model", Text: reply})
				if len(hist) > 16 {
					hist = hist[len(hist)-16:]
				}
				store.History[userID] = hist
				store.mu.Unlock()

				sendMessage(cfg.BotToken, chatID, reply, nil)
			}
		}()
	})

	srv := &http.Server{
		Addr:              ":" + cfg.Port,
		Handler:           mux,
		ReadHeaderTimeout: 15 * time.Second,
	}

	go func() {
		log.Printf("NEXORA AI server :%s da ishlayapti...", cfg.Port)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatal(err)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
}