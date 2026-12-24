package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"html"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

const baseSystemInstruction = `Sen NEXORA AI — yuqori IQ, keskin mantiq va tezkor ijroga ega yordamchisan (muallif: @qwesz1).
Asosiy qoidalar:
1. Foydalanuvchi qaysi tilda yozsa, o'sha tilda javob ber.
2. Birinchi gapda asosiy xulosa yoki yechimni ber; suv quymа.
3. Kod va xatolarda: avval ildiz sabab (root cause), keyin ishlaydigan yechim, oxirida qisqa tekshiruv.
4. Taqqoslash va bahsda: aniq mezonlar, kuchli/zaif tomonlar va yakuniy pozitsiya.
5. Xomaki taxminni faktdek ko'rsatma; noaniq joyni ochiq ayt.`

type Config struct {
	BotToken   string
	GeminiKey  string
	Model      string
	AdminID    int64
	WebhookURL string
	Port       string
	AllowedDB  string
}

type Part struct {
	Text       string      `json:"text,omitempty"`
	InlineData *InlineData `json:"inline_data,omitempty"`
}

type InlineData struct {
	MimeType string `json:"mime_type"`
	Data     string `json:"data"`
}

type Content struct {
	Role  string `json:"role,omitempty"`
	Parts []Part `json:"parts"`
}

type ThinkingConfig struct {
	ThinkingBudget int `json:"thinking_budget,omitempty"`
}

type GenerationConfig struct {
	Temperature     float64         `json:"temperature,omitempty"`
	MaxOutputTokens int             `json:"max_output_tokens,omitempty"`
	ThinkingConfig  *ThinkingConfig `json:"thinking_config,omitempty"`
}

type GeminiRequest struct {
	SystemInstruction *Content          `json:"system_instruction,omitempty"`
	Contents          []Content         `json:"contents"`
	GenerationConfig  *GenerationConfig `json:"generationConfig,omitempty"`
}

type GeminiResponse struct {
	Candidates []struct {
		Content struct {
			Parts []struct {
				Text string `json:"text"`
			} `json:"parts"`
		} `json:"content"`
	} `json:"candidates"`
}

type TGPhoto struct {
	FileID string `json:"file_id"`
}

type TGMedia struct {
	FileID   string `json:"file_id"`
	FileName string `json:"file_name"`
	MimeType string `json:"mime_type"`
}

type TGUser struct {
	ID        int64  `json:"id"`
	FirstName string `json:"first_name"`
	Username  string `json:"username"`
}

type TGMessage struct {
	MessageID int       `json:"message_id"`
	Text      string    `json:"text"`
	Caption   string    `json:"caption"`
	Chat      struct {
		ID int64 `json:"id"`
	} `json:"chat"`
	From     *TGUser   `json:"from"`
	Photo    []TGPhoto `json:"photo"`
	Voice    *TGMedia  `json:"voice"`
	Audio    *TGMedia  `json:"audio"`
	Video    *TGMedia  `json:"video"`
	Document *TGMedia  `json:"document"`
}

type TGCallbackQuery struct {
	ID      string     `json:"id"`
	From    TGUser     `json:"from"`
	Message *TGMessage `json:"message"`
	Data    string     `json:"data"`
}

type TGUpdate struct {
	UpdateID      int64            `json:"update_id"`
	Message       *TGMessage       `json:"message"`
	CallbackQuery *TGCallbackQuery `json:"callback_query"`
}

type Bot struct {
	cfg        Config
	httpClient *http.Client
	sem        chan struct{}
	mu         sync.Mutex
	sessions   map[int64][]Content
	modes      map[int64]string
	allowed    map[int64]bool
	pending    map[int64]TGUser
}

func loadDotEnv(path string) {
	data, err := os.ReadFile(path)
	if err != nil {
		return
	}
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		parts := strings.SplitN(line, "=", 2)
		if len(parts) != 2 {
			continue
		}
		k := strings.TrimSpace(parts[0])
		v := strings.Trim(strings.TrimSpace(parts[1]), `"'`)
		if os.Getenv(k) == "" {
			_ = os.Setenv(k, v)
		}
	}
}

func loadConfig() Config {
	loadDotEnv(".env")
	model := strings.TrimSpace(os.Getenv("GEMINI_MODEL"))
	if model == "" {
		model = "gemini-3.5-flash-lite"
	}
	port := strings.TrimSpace(os.Getenv("PORT"))
	if port == "" {
		port = "8080"
	}
	allowedDB := strings.TrimSpace(os.Getenv("ALLOWED_DB"))
	if allowedDB == "" {
		allowedDB = "allowed.json"
	}
	var adminID int64
	if raw := strings.TrimSpace(os.Getenv("ADMIN_ID")); raw != "" {
		adminID, _ = strconv.ParseInt(raw, 10, 64)
	}
	return Config{
		BotToken:   strings.TrimSpace(os.Getenv("BOT_TOKEN")),
		GeminiKey:  strings.TrimSpace(os.Getenv("GEMINI_API_KEY")),
		Model:      model,
		AdminID:    adminID,
		WebhookURL: strings.TrimSpace(os.Getenv("WEBHOOK_URL")),
		Port:       port,
		AllowedDB:  allowedDB,
	}
}

func (b *Bot) loadAllowed() {
	raw, err := os.ReadFile(b.cfg.AllowedDB)
	if err != nil {
		return
	}
	var ids []int64
	if err := json.Unmarshal(raw, &ids); err != nil {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	for _, id := range ids {
		b.allowed[id] = true
	}
}

func (b *Bot) saveAllowedLocked() {
	ids := make([]int64, 0, len(b.allowed))
	for id, ok := range b.allowed {
		if ok {
			ids = append(ids, id)
		}
	}
	raw, err := json.MarshalIndent(ids, "", "  ")
	if err == nil {
		_ = os.WriteFile(b.cfg.AllowedDB, raw, 0o600)
	}
}

func (b *Bot) isAllowed(userID int64) bool {
	if b.cfg.AdminID == 0 || userID == b.cfg.AdminID {
		return true
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.allowed[userID]
}

func (b *Bot) setAllowed(userID int64, ok bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if ok {
		b.allowed[userID] = true
	} else {
		delete(b.allowed, userID)
	}
	delete(b.pending, userID)
	b.saveAllowedLocked()
}

func (b *Bot) getMode(chatID int64) string {
	b.mu.Lock()
	defer b.mu.Unlock()
	if m := b.modes[chatID]; m != "" {
		return m
	}
	return "auto"
}

func (b *Bot) setMode(chatID int64, mode string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.modes[chatID] = mode
}

func detectMode(text string) string {
	t := strings.ToLower(text)
	switch {
	case strings.ContainsAny(t, "{}();") || strings.Contains(t, "error") || strings.Contains(t, "traceback") ||
		strings.Contains(t, "golang") || strings.Contains(t, "python") || strings.Contains(t, "sql") || strings.Contains(t, "kod"):
		return "code"
	case strings.Contains(t, "vs") || strings.Contains(t, "solishtir") || strings.Contains(t, "kim kuchli") || strings.Contains(t, "bahs"):
		return "debate"
	default:
		return "fast"
	}
}

func buildPersona(mode, prompt string) (string, GenerationConfig) {
	eff := mode
	if eff == "auto" {
		eff = detectMode(prompt)
	}
	switch eff {
	case "code":
		return baseSystemInstruction + "\nRejim: SENIOR ENGINEER. Xato sababi, aniq fix, ishlaydigan kod va qisqa tekshiruv ber.",
			GenerationConfig{Temperature: 0.35, MaxOutputTokens: 2048, ThinkingConfig: &ThinkingConfig{ThinkingBudget: 1024}}
	case "debate":
		return baseSystemInstruction + "\nRejim: ANALITIK BAHSDOS. Kuchli dalillar, kamchiliklar va oxirida qisqa hukm chiqar.",
			GenerationConfig{Temperature: 0.85, MaxOutputTokens: 1600, ThinkingConfig: &ThinkingConfig{ThinkingBudget: 512}}
	default:
		return baseSystemInstruction + "\nRejim: TEZKOR IQ. Qisqa, aniq, zamonaviy javob ber.",
			GenerationConfig{Temperature: 0.65, MaxOutputTokens: 1200}
	}
}

var (
	codeBlockRe = regexp.MustCompile("(?s)```([a-zA-Z0-9_-]*)\\n(.*?)```")
	inlineCode  = regexp.MustCompile("`([^`\\n]+)`")
	boldRe      = regexp.MustCompile(`\*\*(.+?)\*\*`)
)

func mdToTelegramHTML(md string) string {
	var blocks []string
	protected := codeBlockRe.ReplaceAllStringFunc(md, func(match string) string {
		sub := codeBlockRe.FindStringSubmatch(match)
		lang := strings.TrimSpace(sub[1])
		code := html.EscapeString(strings.TrimRight(sub[2], "\r\n"))
		var tag string
		if lang != "" {
			tag = fmt.Sprintf(`<pre><code class="language-%s">%s</code></pre>`, html.EscapeString(lang), code)
		} else {
			tag = fmt.Sprintf(`<pre><code>%s</code></pre>`, code)
		}
		idx := len(blocks)
		blocks = append(blocks, tag)
		return fmt.Sprintf("@@CODEBLOCK_%d@@", idx)
	})

	escaped := html.EscapeString(protected)
	escaped = boldRe.ReplaceAllString(escaped, "<b>$1</b>")
	escaped = inlineCode.ReplaceAllString(escaped, "<code>$1</code>")

	for i, tag := range blocks {
		escaped = strings.ReplaceAll(escaped, html.EscapeString(fmt.Sprintf("@@CODEBLOCK_%d@@", i)), tag)
	}
	return escaped
}

func (b *Bot) getHistory(chatID int64) []Content {
	b.mu.Lock()
	defer b.mu.Unlock()
	src := b.sessions[chatID]
	out := make([]Content, len(src))
	copy(out, src)
	return out
}

func (b *Bot) appendHistory(chatID int64, userLabel, answer string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	h := b.sessions[chatID]
	h = append(h,
		Content{Role: "user", Parts: []Part{{Text: userLabel}}},
		Content{Role: "model", Parts: []Part{{Text: answer}}},
	)
	const maxMessages = 16 // Free RAM uchun ixcham kontekst
	if len(h) > maxMessages {
		h = h[len(h)-maxMessages:]
	}
	b.sessions[chatID] = h
}

func (b *Bot) clearHistory(chatID int64) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.sessions[chatID] = nil
}

func (b *Bot) tgPost(method string, payload interface{}) error {
	body, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	url := fmt.Sprintf("https://api.telegram.org/bot%s/%s", b.cfg.BotToken, method)
	resp, err := b.httpClient.Post(url, "application/json", bytes.NewReader(body))
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 {
		raw, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("telegram %s error (%d): %s", method, resp.StatusCode, string(raw))
	}
	return nil
}

func mainKeyboard() map[string]interface{} {
	return map[string]interface{}{
		"inline_keyboard": [][]map[string]string{
			{
				{"text": "🧠 Rejim", "callback_data": "mode_menu"},
				{"text": "🧹 Tozalash", "callback_data": "clear"},
			},
			{
				{"text": "📊 Holat", "callback_data": "stats"},
				{"text": "🛰 @qwesz1", "callback_data": "creator"},
			},
		},
	}
}

func modeKeyboard() map[string]interface{} {
	return map[string]interface{}{
		"inline_keyboard": [][]map[string]string{
			{
				{"text": "⚡ Auto", "callback_data": "mode:auto"},
				{"text": "💻 Code", "callback_data": "mode:code"},
			},
			{
				{"text": "⚔️ Debate", "callback_data": "mode:debate"},
				{"text": "🚀 Fast", "callback_data": "mode:fast"},
			},
		},
	}
}

func (b *Bot) sendHTML(chatID int64, replyToID int, htmlText string, markup map[string]interface{}) {
	clean := strings.TrimSpace(htmlText)
	if clean == "" {
		clean = "Javob shakllantirilmadi."
	}
	runes := []rune(clean)
	for i := 0; i < len(runes); i += 3900 {
		end := i + 3900
		if end > len(runes) {
			end = len(runes)
		}
		payload := map[string]interface{}{
			"chat_id":    chatID,
			"text":       string(runes[i:end]),
			"parse_mode": "HTML",
		}
		if replyToID > 0 && i == 0 {
			payload["reply_to_message_id"] = replyToID
		}
		if markup != nil && end == len(runes) {
			payload["reply_markup"] = markup
		}
		if err := b.tgPost("sendMessage", payload); err != nil {
			delete(payload, "parse_mode")
			payload["text"] = html.UnescapeString(payload["text"].(string))
			_ = b.tgPost("sendMessage", payload)
		}
	}
}

func (b *Bot) answerCallback(callbackID, text string) {
	_ = b.tgPost("answerCallbackQuery", map[string]interface{}{
		"callback_query_id": callbackID,
		"text":              text,
		"show_alert":        false,
	})
}

func (b *Bot) sendTyping(chatID int64) {
	_ = b.tgPost("sendChatAction", map[string]interface{}{
		"chat_id": chatID,
		"action":  "typing",
	})
}

func greetingText(user *TGUser, mode string) string {
	name := "do‘stim"
	if user != nil && strings.TrimSpace(user.FirstName) != "" {
		name = html.EscapeString(strings.TrimSpace(user.FirstName))
	}
	return fmt.Sprintf(
		"⚡ <b>NEXORA AI</b> (Go Engine) aloqada, <b>%s</b>!\n"+
			"Rejim: <code>%s</code> • Xotira: <code>aktiv</code>\n\n"+
			"• <b>Kod &amp; Debug</b> — sabab, diff va tayyor fix\n"+
			"• <b>Tahlil &amp; Bahs</b> — dalil va aniq hukm\n"+
			"• <b>Media</b> — rasm, ovoz, video, hujjat\n\n"+
			"Buyruqlar: /mode • /stats • /clear",
		name, html.EscapeString(mode),
	)
}

func (b *Bot) downloadTGFile(fileID string) ([]byte, error) {
	infoURL := fmt.Sprintf("https://api.telegram.org/bot%s/getFile?file_id=%s", b.cfg.BotToken, fileID)
	resp, err := b.httpClient.Get(infoURL)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	var res struct {
		OK     bool `json:"ok"`
		Result struct {
			FilePath string `json:"file_path"`
		} `json:"result"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&res); err != nil || !res.OK {
		return nil, errors.New("getFile xato")
	}

	fileURL := fmt.Sprintf("https://api.telegram.org/file/bot%s/%s", b.cfg.BotToken, res.Result.FilePath)
	fResp, err := b.httpClient.Get(fileURL)
	if err != nil {
		return nil, err
	}
	defer fResp.Body.Close()
	return io.ReadAll(fResp.Body)
}

func (b *Bot) callGemini(sys string, genCfg GenerationConfig, contents []Content) (string, error) {
	b.sem <- struct{}{}
	defer func() { <-b.sem }()

	reqBody := GeminiRequest{
		SystemInstruction: &Content{Parts: []Part{{Text: sys}}},
		Contents:          contents,
		GenerationConfig:  &genCfg,
	}
	raw, err := json.Marshal(reqBody)
	if err != nil {
		return "", err
	}

	endpoint := fmt.Sprintf(
		"https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s",
		b.cfg.Model, b.cfg.GeminiKey,
	)
	resp, err := b.httpClient.Post(endpoint, "application/json", bytes.NewReader(raw))
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)
	// ThinkingConfig qo'llanmasa, fallback qilib qayta urinish
	if resp.StatusCode == http.StatusBadRequest && genCfg.ThinkingConfig != nil {
		genCfg.ThinkingConfig = nil
		return b.callGemini(sys, genCfg, contents)
	}
	if resp.StatusCode >= 300 {
		return "", fmt.Errorf("gemini error (%d): %s", resp.StatusCode, string(body))
	}

	var gRes GeminiResponse
	if err := json.Unmarshal(body, &gRes); err != nil {
		return "", err
	}
	var sb strings.Builder
	if len(gRes.Candidates) > 0 {
		for _, p := range gRes.Candidates[0].Content.Parts {
			sb.WriteString(p.Text)
		}
	}
	answer := strings.TrimSpace(sb.String())
	if answer == "" {
		return "", errors.New("Gemini bo'sh javob qaytardi")
	}
	return answer, nil
}

func (b *Bot) askGemini(chatID int64, parts []Part, label string, promptText string) (string, error) {
	history := b.getHistory(chatID)
	contents := append(history, Content{Role: "user", Parts: parts})
	sys, genCfg := buildPersona(b.getMode(chatID), promptText)

	answer, err := b.callGemini(sys, genCfg, contents)
	if err != nil {
		return "", err
	}
	b.appendHistory(chatID, label, answer)
	return answer, nil
}

func guessMime(name, fallback string) string {
	if fallback != "" {
		return fallback
	}
	switch strings.ToLower(filepath.Ext(name)) {
	case ".jpg", ".jpeg":
		return "image/jpeg"
	case ".png":
		return "image/png"
	case ".ogg":
		return "audio/ogg"
	case ".mp3":
		return "audio/mpeg"
	case ".mp4":
		return "video/mp4"
	case ".pdf":
		return "application/pdf"
	default:
		return "application/octet-stream"
	}
}

func (b *Bot) notifyAdminAccessRequest(user TGUser) {
	if b.cfg.AdminID == 0 {
		return
	}
	b.mu.Lock()
	b.pending[user.ID] = user
	b.mu.Unlock()

	uname := "-"
	if user.Username != "" {
		uname = "@" + html.EscapeString(user.Username)
	}
	text := fmt.Sprintf(
		"📩 <b>Yangi kirish so‘rovi</b>\nIsm: <b>%s</b>\nUsername: %s\nID: <code>%d</code>",
		html.EscapeString(user.FirstName), uname, user.ID,
	)
	markup := map[string]interface{}{
		"inline_keyboard": [][]map[string]string{
			{
				{"text": "✅ Ruxsat berish", "callback_data": fmt.Sprintf("allow:%d", user.ID)},
				{"text": "❌ Rad etish", "callback_data": fmt.Sprintf("deny:%d", user.ID)},
			},
		},
	}
	b.sendHTML(b.cfg.AdminID, 0, text, markup)
}

func (b *Bot) handleCallback(cb *TGCallbackQuery) {
	if cb == nil || cb.Message == nil {
		return
	}
	chatID := cb.Message.Chat.ID
	data := cb.Data

	if strings.HasPrefix(data, "mode:") {
		mode := strings.TrimPrefix(data, "mode:")
		b.setMode(chatID, mode)
		b.answerCallback(cb.ID, "Rejim: "+mode)
		b.sendHTML(chatID, 0, fmt.Sprintf("🧠 Rejim o‘zgardi: <code>%s</code>", html.EscapeString(mode)), mainKeyboard())
		return
	}
	if strings.HasPrefix(data, "allow:") || strings.HasPrefix(data, "deny:") {
		if cb.From.ID != b.cfg.AdminID {
			b.answerCallback(cb.ID, "Faqat admin")
			return
		}
		parts := strings.SplitN(data, ":", 2)
		targetID, err := strconv.ParseInt(parts[1], 10, 64)
		if err != nil {
			return
		}
		if parts[0] == "allow" {
			b.setAllowed(targetID, true)
			b.answerCallback(cb.ID, "Tasdiqlandi")
			b.sendHTML(chatID, 0, fmt.Sprintf("✅ <code>%d</code> ruxsat oldi.", targetID), nil)
			b.sendHTML(targetID, 0, "🎉 <b>NEXORA AI</b> kirishni tasdiqladi! Endi yozishingiz mumkin.", mainKeyboard())
		} else {
			b.setAllowed(targetID, false)
			b.answerCallback(cb.ID, "Rad etildi")
			b.sendHTML(chatID, 0, fmt.Sprintf("❌ <code>%d</code> rad etildi.", targetID), nil)
		}
		return
	}

	switch data {
	case "req_access":
		b.notifyAdminAccessRequest(cb.From)
		b.answerCallback(cb.ID, "So‘rov yuborildi")
		b.sendHTML(chatID, 0, "📨 So‘rov adminga yuborildi. Kuting.", nil)
	case "mode_menu":
		b.answerCallback(cb.ID, "Rejim tanlang")
		b.sendHTML(chatID, 0, "🧠 <b>IQ Rejimni tanlang:</b>", modeKeyboard())
	case "clear":
		b.clearHistory(chatID)
		b.answerCallback(cb.ID, "Tozalandi")
		b.sendHTML(chatID, 0, "🧹 <b>Kontekst tozalandi.</b>", mainKeyboard())
	case "stats":
		b.mu.Lock()
		histLen := len(b.sessions[chatID])
		allowedCount := len(b.allowed)
		b.mu.Unlock()
		b.answerCallback(cb.ID, "Holat")
		b.sendHTML(chatID, 0, fmt.Sprintf("📊 Rejim: <code>%s</code>\nXotira: <code>%d</code> xabar\nRuxsatlilar: <code>%d</code>", b.getMode(chatID), histLen, allowedCount), mainKeyboard())
	case "creator":
		b.answerCallback(cb.ID, "@qwesz1")
		b.sendHTML(chatID, 0, "🛰 <b>NEXORA AI</b> — <b>@qwesz1</b>\nModel: <code>"+html.EscapeString(b.cfg.Model)+"</code>", mainKeyboard())
	}
}

func (b *Bot) handleUpdate(upd TGUpdate) {
	if upd.CallbackQuery != nil {
		b.handleCallback(upd.CallbackQuery)
		return
	}
	msg := upd.Message
	if msg == nil {
		return
	}
	chatID := msg.Chat.ID
	var user TGUser
	if msg.From != nil {
		user = *msg.From
	}
	userID := user.ID
	if userID == 0 {
		userID = chatID
		user.ID = chatID
	}

	cmd := strings.TrimSpace(msg.Text)
	switch {
	case strings.HasPrefix(cmd, "/start"):
		b.sendHTML(chatID, msg.MessageID, greetingText(&user, b.getMode(chatID)), mainKeyboard())
		return
	case strings.HasPrefix(cmd, "/mode"):
		b.sendHTML(chatID, msg.MessageID, "🧠 <b>IQ Rejimni tanlang:</b>", modeKeyboard())
		return
	case strings.HasPrefix(cmd, "/clear"):
		b.clearHistory(chatID)
		b.sendHTML(chatID, msg.MessageID, "🧹 <b>Suhbat xotirasi tozalandi.</b>", mainKeyboard())
		return
	case strings.HasPrefix(cmd, "/stats"):
		b.mu.Lock()
		histLen := len(b.sessions[chatID])
		allowedCount := len(b.allowed)
		b.mu.Unlock()
		b.sendHTML(chatID, msg.MessageID, fmt.Sprintf("📊 Rejim: <code>%s</code>\nXotira: <code>%d</code>\nRuxsatlilar: <code>%d</code>", b.getMode(chatID), histLen, allowedCount), mainKeyboard())
		return
	}

	if !b.isAllowed(userID) {
		markup := map[string]interface{}{
			"inline_keyboard": [][]map[string]string{
				{{"text": "📩 Ruxsat so‘rash", "callback_data": "req_access"}},
			},
		}
		b.sendHTML(chatID, msg.MessageID, "🔒 <b>Kirish yopiq.</b> Pastdagi tugma orqali ruxsat so‘rang.", markup)
		return
	}

	b.sendTyping(chatID)

	if strings.TrimSpace(msg.Text) != "" {
		text := strings.TrimSpace(msg.Text)
		answer, err := b.askGemini(chatID, []Part{{Text: text}}, text, text)
		if err != nil {
			log.Printf("text error: %v", err)
			b.sendHTML(chatID, msg.MessageID, "⚠️ <b>NEXORA AI</b> hozir javob bera olmadi.", nil)
			return
		}
		b.sendHTML(chatID, msg.MessageID, mdToTelegramHTML(answer), nil)
		return
	}

	var fileID, mimeType, label string
	switch {
	case len(msg.Photo) > 0:
		fileID = msg.Photo[len(msg.Photo)-1].FileID
		mimeType, label = "image/jpeg", "[Rasm yuborildi]"
	case msg.Voice != nil:
		fileID = msg.Voice.FileID
		mimeType, label = guessMime("", msg.Voice.MimeType), "[Ovozli xabar yuborildi]"
	case msg.Audio != nil:
		fileID = msg.Audio.FileID
		mimeType, label = guessMime(msg.Audio.FileName, msg.Audio.MimeType), "[Audio yuborildi]"
	case msg.Video != nil:
		fileID = msg.Video.FileID
		mimeType, label = guessMime(msg.Video.FileName, msg.Video.MimeType), "[Video yuborildi]"
	case msg.Document != nil:
		fileID = msg.Document.FileID
		mimeType = guessMime(msg.Document.FileName, msg.Document.MimeType)
		label = fmt.Sprintf("[Fayl yuborildi: %s]", msg.Document.FileName)
	default:
		b.sendHTML(chatID, msg.MessageID, "Bu fayl turini o‘qib bo‘lmadi.", nil)
		return
	}

	data, err := b.downloadTGFile(fileID)
	if err != nil {
		log.Printf("download error: %v", err)
		b.sendHTML(chatID, msg.MessageID, "⚠️ Faylni yuklab olishda xato yuz berdi.", nil)
		return
	}
	if len(data) > 15*1024*1024 {
		b.sendHTML(chatID, msg.MessageID, "⚠️ Fayl 15 MB dan katta.", nil)
		return
	}

	prompt := strings.TrimSpace(msg.Caption)
	if prompt == "" {
		prompt = "Ushbu faylni tahlil qilib, aniq va foydali javob ber."
	}
	parts := []Part{
		{InlineData: &InlineData{MimeType: mimeType, Data: base64.StdEncoding.EncodeToString(data)}},
		{Text: prompt},
	}
	answer, err := b.askGemini(chatID, parts, label+" "+prompt, prompt)
	if err != nil {
		log.Printf("media error: %v", err)
		b.sendHTML(chatID, msg.MessageID, "⚠️ Faylni tahlil qilishda xato yuz berdi.", nil)
		return
	}
	b.sendHTML(chatID, msg.MessageID, mdToTelegramHTML(answer), nil)
}

func (b *Bot) runPolling() {
	log.Println("NEXORA AI Go bot polling rejimida ishga tushmoqda...")
	var offset int64
	for {
		url := fmt.Sprintf("https://api.telegram.org/bot%s/getUpdates?timeout=30&offset=%d", b.cfg.BotToken, offset)
		resp, err := b.httpClient.Get(url)
		if err != nil {
			log.Printf("polling error: %v", err)
			time.Sleep(3 * time.Second)
			continue
		}
		var res struct {
			OK     bool       `json:"ok"`
			Result []TGUpdate `json:"result"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&res); err == nil && res.OK {
			for _, upd := range res.Result {
				offset = upd.UpdateID + 1
				go b.handleUpdate(upd)
			}
		}
		resp.Body.Close()
	}
}

func main() {
	cfg := loadConfig()
	if cfg.BotToken == "" {
		log.Fatal(".env yoki env da BOT_TOKEN yo'q")
	}
	if cfg.GeminiKey == "" {
		log.Fatal(".env yoki env da GEMINI_API_KEY yo'q")
	}

	bot := &Bot{
		cfg:        cfg,
		httpClient: &http.Client{Timeout: 60 * time.Second},
		sem:        make(chan struct{}, 3),
		sessions:   make(map[int64][]Content),
		modes:      make(map[int64]string),
		allowed:    make(map[int64]bool),
		pending:    make(map[int64]TGUser),
	}
	bot.loadAllowed()

	if cfg.WebhookURL != "" {
		webhookTarget := strings.TrimRight(cfg.WebhookURL, "/") + "/telegram/webhook"
		if err := bot.tgPost("setWebhook", map[string]string{"url": webhookTarget}); err != nil {
			log.Printf("setWebhook xato: %v", err)
		} else {
			log.Printf("Webhook o'rnatildi: %s", webhookTarget)
		}

		http.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprintln(w, "ok")
		})
		http.HandleFunc("/telegram/webhook", func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost {
				w.WriteHeader(http.StatusMethodNotAllowed)
				return
			}
			var upd TGUpdate
			if err := json.NewDecoder(r.Body).Decode(&upd); err != nil {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			go bot.handleUpdate(upd)
			w.WriteHeader(http.StatusOK)
		})

		log.Printf("Server :%s da ishlayapti...", cfg.Port)
		log.Fatal(http.ListenAndServe(":"+cfg.Port, nil))
	}

	bot.runPolling()
}