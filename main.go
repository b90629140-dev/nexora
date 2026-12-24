package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"html"
	"io"
	"log"
	"net/http"
	"os"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

type Config struct {
	BotToken     string
	GeminiAPIKey string
	GeminiModel  string
	AdminID      int64
	WebhookURL   string
	Port         string
}

type Store struct {
	mu      sync.RWMutex
	path    string
	Allowed map[int64]bool       `json:"allowed"`
	Modes   map[int64]string     `json:"modes"`
	History map[int64][][2]string `json:"-"`
}

func loadStore(path string) *Store {
	s := &Store{
		path:    path,
		Allowed: map[int64]bool{},
		Modes:   map[int64]string{},
		History: map[int64][][2]string{},
	}
	data, err := os.ReadFile(path)
	if err == nil {
		_ = json.Unmarshal(data, s)
	}
	return s
}

func (s *Store) saveLocked() {
	data, err := json.MarshalIndent(s, "", "  ")
	if err == nil {
		_ = os.WriteFile(s.path, data, 0600)
	}
}

func (s *Store) isAllowed(userID, adminID int64) bool {
	if userID == adminID {
		return true
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.Allowed[userID]
}

func (s *Store) allowUser(userID int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Allowed[userID] = true
	s.saveLocked()
}

func (s *Store) getMode(userID int64) string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if m := s.Modes[userID]; m != "" {
		return m
	}
	return "fast"
}

func (s *Store) setMode(userID int64, mode string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Modes[userID] = mode
	s.saveLocked()
}

var (
	codeBlockRe = regexp.MustCompile("(?s)```([a-zA-Z0-9_-]*)\\n?(.*?)```")
	inlineCodeRe = regexp.MustCompile("`([^`]+)`")
	boldRe       = regexp.MustCompile(`\*\*(.+?)\*\*`)
)

func mdToTelegramHTML(text string) string {
	var placeholders []string
	out := codeBlockRe.ReplaceAllStringFunc(text, func(m string) string {
		sub := codeBlockRe.FindStringSubmatch(m)
		body := html.EscapeString(strings.TrimSpace(sub[2]))
		idx := len(placeholders)
		placeholders = append(placeholders, fmt.Sprintf("<pre><code>%s</code></pre>", body))
		return fmt.Sprintf("@@CODEBLOCK_%d@@", idx)
	})
	out = html.EscapeString(out)
	out = boldRe.ReplaceAllString(out, "<b>$1</b>")
	out = inlineCodeRe.ReplaceAllString(out, "<code>$1</code>")
	for i, block := range placeholders {
		out = strings.ReplaceAll(out, fmt.Sprintf("@@CODEBLOCK_%d@@", i), block)
	}
	return out
}

func systemPromptForMode(mode string) string {
	switch mode {
	case "code":
		return "You are NEXORA AI in Code mode. Give concise, accurate code and technical explanations."
	case "debate":
		return "You are NEXORA AI in Debate mode. Give sharp, structured, logical arguments with a clear verdict."
	default:
		return "You are NEXORA AI. Answer clearly, concisely, and helpfully."
	}
}

func callGemini(cfg Config, mode string, history [][2]string, userMsg string) (string, error) {
	type part struct {
		Text string `json:"text"`
	}
	type content struct {
		Role  string `json:"role"`
		Parts []part `json:"parts"`
	}
	contents := make([]content, 0, len(history)+1)
	for _, turn := range history {
		contents = append(contents, content{Role: turn[0], Parts: []part{{Text: turn[1]}}})
	}
	contents = append(contents, content{Role: "user", Parts: []part{{Text: userMsg}}})

	payload := map[string]any{
		"system_instruction": content{Parts: []part{{Text: systemPromptForMode(mode)}}},
		"contents":           contents,
	}
	body, _ := json.Marshal(payload)

	url := fmt.Sprintf("https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s", cfg.GeminiModel, cfg.GeminiAPIKey)
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")

	client := &http.Client{Timeout: 45 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode >= 300 {
		return "", fmt.Errorf("gemini %d: %s", resp.StatusCode, string(raw))
	}

	var parsed struct {
		Candidates []struct {
			Content struct {
				Parts []struct {
					Text string `json:"text"`
				} `json:"parts"`
			} `json:"content"`
		} `json:"candidates"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return "", err
	}
	if len(parsed.Candidates) == 0 || len(parsed.Candidates[0].Content.Parts) == 0 {
		return "Javob qaytmadi.", nil
	}
	return parsed.Candidates[0].Content.Parts[0].Text, nil
}

func sendTG(botToken string, payload map[string]any) {
	body, _ := json.Marshal(payload)
	url := fmt.Sprintf("https://api.telegram.org/bot%s/sendMessage", botToken)
	resp, err := http.Post(url, "application/json", bytes.NewReader(body))
	if err != nil {
		log.Println("sendMessage error:", err)
		return
	}
	defer resp.Body.Close()
}

func answerCallback(botToken, callbackID, text string) {
	body, _ := json.Marshal(map[string]any{
		"callback_query_id": callbackID,
		"text":              text,
	})
	url := fmt.Sprintf("https://api.telegram.org/bot%s/answerCallbackQuery", botToken)
	resp, err := http.Post(url, "application/json", bytes.NewReader(body))
	if err == nil {
		resp.Body.Close()
	}
}

func setWebhook(cfg Config) {
	if cfg.WebhookURL == "" {
		return
	}
	hook := strings.TrimRight(cfg.WebhookURL, "/") + "/telegram/webhook"
	url := fmt.Sprintf("https://api.telegram.org/bot%s/setWebhook?url=%s", cfg.BotToken, hook)
	resp, err := http.Get(url)
	if err != nil {
		log.Println("setWebhook error:", err)
		return
	}
	defer resp.Body.Close()
	log.Println("Webhook o'rnatildi:", hook)
}

func main() {
	adminID, _ := strconv.ParseInt(os.Getenv("ADMIN_ID"), 10, 64)
	port := os.Getenv("PORT")
	if port == "" {
		port = "10000"
	}
	model := os.Getenv("GEMINI_MODEL")
	if model == "" {
		model = "gemini-3.5-flash-lite"
	}
	cfg := Config{
		BotToken:     os.Getenv("BOT_TOKEN"),
		GeminiAPIKey: os.Getenv("GEMINI_API_KEY"),
		GeminiModel:  model,
		AdminID:      adminID,
		WebhookURL:   os.Getenv("WEBHOOK_URL"),
		Port:         port,
	}
	if cfg.BotToken == "" || cfg.GeminiAPIKey == "" {
		log.Fatal("BOT_TOKEN yoki GEMINI_API_KEY topilmadi")
	}

	store := loadStore("allowed.json")
	sem := make(chan struct{}, 4)

	go setWebhook(cfg)

	http.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})

	http.HandleFunc("/telegram/webhook", func(w http.ResponseWriter, r *http.Request) {
		var upd struct {
			Message *struct {
				Text string `json:"text"`
				Chat struct {
					ID int64 `json:"id"`
				} `json:"chat"`
				From struct {
					ID       int64  `json:"id"`
					Username string `json:"username"`
				} `json:"from"`
			} `json:"message"`
			CallbackQuery *struct {
				ID   string `json:"id"`
				Data string `json:"data"`
				From struct {
					ID int64 `json:"id"`
				} `json:"from"`
			} `json:"callback_query"`
		}
		if err := json.NewDecoder(r.Body).Decode(&upd); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		w.WriteHeader(http.StatusOK)

		if cb := upd.CallbackQuery; cb != nil {
			if cb.From.ID == cfg.AdminID && strings.HasPrefix(cb.Data, "allow:") {
				targetID, err := strconv.ParseInt(strings.TrimPrefix(cb.Data, "allow:"), 10, 64)
				if err == nil {
					store.allowUser(targetID)
					answerCallback(cfg.BotToken, cb.ID, "Ruxsat berildi")
					sendTG(cfg.BotToken, map[string]any{
						"chat_id": targetID,
						"text":    "NEXORA AI uchun ruxsat berildi. /start bosing.",
					})
				}
			}
			return
		}

		msg := upd.Message
		if msg == nil || msg.Text == "" {
			return
		}
		userID := msg.From.ID
		chatID := msg.Chat.ID
		text := strings.TrimSpace(msg.Text)

		if text == "/start" {
			sendTG(cfg.BotToken, map[string]any{
				"chat_id": chatID,
				"text":    "NEXORA AI (Go) tayyor. Rejimlar: /mode fast | /mode code | /mode debate",
			})
			return
		}

		if strings.HasPrefix(text, "/mode ") {
			mode := strings.TrimSpace(strings.TrimPrefix(text, "/mode "))
			if mode == "fast" || mode == "code" || mode == "debate" {
				store.setMode(userID, mode)
				sendTG(cfg.BotToken, map[string]any{"chat_id": chatID, "text": "Rejim o'zgardi: " + mode})
			} else {
				sendTG(cfg.BotToken, map[string]any{"chat_id": chatID, "text": "Faqat: fast, code, debate"})
			}
			return
		}

		if !store.isAllowed(userID, cfg.AdminID) {
			sendTG(cfg.BotToken, map[string]any{
				"chat_id": chatID,
				"text":    "Ruxsat kutilmoqda. Admin tasdiqlashi kerak.",
			})
			if cfg.AdminID != 0 {
				sendTG(cfg.BotToken, map[string]any{
					"chat_id": cfg.AdminID,
					"text":    fmt.Sprintf("Ruxsat so'rovi: @%s (ID: %d)", msg.From.Username, userID),
					"reply_markup": map[string]any{
						"inline_keyboard": [][]map[string]any{
							{{"text": "Tasdiqlash", "callback_data": fmt.Sprintf("allow:%d", userID)}},
						},
					},
				})
			}
			return
		}

		go func() {
			sem <- struct{}{}
			defer func() { <-sem }()

			mode := store.getMode(userID)
			store.mu.RLock()
			hist := append([][2]string(nil), store.History[userID]...)
			store.mu.RUnlock()

			reply, err := callGemini(cfg, mode, hist, text)
			if err != nil {
				log.Println("gemini error:", err)
				sendTG(cfg.BotToken, map[string]any{"chat_id": chatID, "text": "Xatolik yuz berdi, qayta urining."})
				return
			}

			store.mu.Lock()
			hist = append(hist, [2]string{"user", text}, [2]string{"model", reply})
			if len(hist) > 8 {
				hist = hist[len(hist)-8:]
			}
			store.History[userID] = hist
			store.mu.Unlock()

			sendTG(cfg.BotToken, map[string]any{
				"chat_id":    chatID,
				"text":       mdToTelegramHTML(reply),
				"parse_mode": "HTML",
			})
		}()
	})

	log.Printf("Server :%s da ishlayapti...", cfg.Port)
	log.Fatal(http.ListenAndServe(":"+cfg.Port, nil))
}