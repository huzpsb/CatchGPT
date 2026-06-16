package main

import (
	"embed"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

//go:embed bin/export.json
var exportJSON []byte

//go:embed templates
var templateFS embed.FS

var globalData struct {
	Tokenizer  map[string]int       `json:"tokenizer"`
	ModelNames []string             `json:"model_names"`
	Weights    map[string][]float32 `json:"weights"`
	UnkID      int
}

func init() {
	if err := json.Unmarshal(exportJSON, &globalData); err != nil {
		log.Fatalf("解析权重失败: %v", err)
	}

	if id, ok := globalData.Tokenizer["<unk>"]; ok {
		globalData.UnkID = id
	} else {
		globalData.UnkID = 0
	}
}

func tokenize(text string) []int {
	text = strings.ToLower(text)
	runes := []rune(text)
	var tokens []string
	n := len(runes)
	i := 0

	for i < n {
		c := runes[i]
		if c >= 'a' && c <= 'z' {
			start := i
			for i < n && runes[i] >= 'a' && runes[i] <= 'z' {
				i++
			}
			tokens = append(tokens, string(runes[start:i]))
			continue
		}

		if c < 128 {
			start := i
			for i < n && runes[i] == c {
				i++
			}
			count := i - start
			if count >= 2 {
				tokens = append(tokens, string([]rune{c, c}))
			} else {
				tokens = append(tokens, string(c))
			}
			continue
		}

		tokens = append(tokens, string(c))
		i++
	}

	ids := make([]int, len(tokens))
	for j, t := range tokens {
		if id, exists := globalData.Tokenizer[t]; exists {
			ids[j] = id
		} else {
			ids[j] = globalData.UnkID
		}
	}
	return ids
}

func alloc2D(rows, cols int) [][]float32 {
	data := make([]float32, rows*cols)
	out := make([][]float32, rows)
	for i := range out {
		out[i] = data[i*cols : (i+1)*cols]
	}
	return out
}

func conv1d(input [][]float32, weight []float32, bias []float32, out [][]float32, outC, inC, seqLen, kernelSize, pad, groups int) {
	outPerGroup := outC / groups
	inPerGroup := inC / groups
	for oc := 0; oc < outC; oc++ {
		inStart := (oc / outPerGroup) * inPerGroup
		wOffset := oc * inPerGroup * kernelSize
		for t := 0; t < seqLen; t++ {
			var sum float32
			for k := 0; k < kernelSize; k++ {
				inT := t - pad + k
				if inT >= 0 && inT < seqLen {
					for icG := 0; icG < inPerGroup; icG++ {
						ic := inStart + icG
						w := weight[wOffset+icG*kernelSize+k]
						sum += input[ic][inT] * w
					}
				}
			}
			out[oc][t] = sum + bias[oc]
		}
	}
}

func leakyReluInplace(input [][]float32) {
	for c := range input {
		for t := range input[c] {
			if input[c][t] < 0 {
				input[c][t] *= 0.01
			}
		}
	}
}

func globalAvgPool(input [][]float32) []float32 {
	c := len(input)
	if c == 0 {
		return nil
	}
	seqLen := len(input[0])
	out := make([]float32, c)
	if seqLen == 0 {
		return out
	}
	for i := 0; i < c; i++ {
		var sum float32
		for t := 0; t < seqLen; t++ {
			sum += input[i][t]
		}
		out[i] = sum / float32(seqLen)
	}
	return out
}

func linear(input []float32, weight []float32, bias []float32, outF, inF int) []float32 {
	out := make([]float32, outF)
	for o := 0; o < outF; o++ {
		var sum float32
		wOffset := o * inF
		for i := 0; i < inF; i++ {
			sum += input[i] * weight[wOffset+i]
		}
		out[o] = sum + bias[o]
	}
	return out
}

func softmax(logits []float32) []float32 {
	if len(logits) == 0 {
		return nil
	}
	maxLogit := float64(logits[0])
	for _, v := range logits {
		if float64(v) > maxLogit {
			maxLogit = float64(v)
		}
	}
	var sumExp float64
	res := make([]float32, len(logits))
	for i, v := range logits {
		expV := math.Exp(float64(v) - maxLogit)
		res[i] = float32(expV)
		sumExp += expV
	}
	for i := range res {
		res[i] = float32(float64(res[i]) / sumExp)
	}
	return res
}

// runTextCNN 接收预分配的 step1, step2 和 finalOut 缓冲区块
func runTextCNN(x [][]float32, prefix string, seqLen, base int, step1, step2, finalOut [][]float32) {
	w := globalData.Weights

	conv1d(x[0:base*4], w[prefix+"dw_conv1.weight"], w[prefix+"dw_conv1.bias"], step1[0:base*4], base*4, base*4, seqLen, 3, 1, base*4)
	conv1d(x[base*4:base*6], w[prefix+"dw_conv2.weight"], w[prefix+"dw_conv2.bias"], step1[base*4:base*6], base*2, base*2, seqLen, 9, 4, base*2)
	conv1d(x[base*6:base*7], w[prefix+"dw_conv3.weight"], w[prefix+"dw_conv3.bias"], step1[base*6:base*7], base, base, seqLen, 27, 13, base)
	conv1d(x[base*7:base*8], w[prefix+"dw_conv4.weight"], w[prefix+"dw_conv4.bias"], step1[base*7:base*8], base, base, seqLen, 81, 40, base)

	conv1d(x, w[prefix+"pw1_part1.weight"], w[prefix+"pw1_part1.bias"], step2[0:base*2], base*2, base*8, seqLen, 1, 0, 1)
	conv1d(step1, w[prefix+"pw1_part2.weight"], w[prefix+"pw1_part2.bias"], step2[base*2:base*4], base*2, base*8, seqLen, 1, 0, 1)

	// 使用 Slice 的表头复制替代底层 float 拷贝（非常轻量，无 GC 压力）
	catInStep1 := make([][]float32, base*16)
	copy(catInStep1[:base*8], x)
	copy(catInStep1[base*8:], step1)

	conv1d(catInStep1, w[prefix+"pw1_part3.weight"], w[prefix+"pw1_part3.bias"], step2[base*4:base*8], base*4, base*16, seqLen, 1, 0, 1)

	// Final: 结果输出到 finalOut
	conv1d(step2, w[prefix+"pw2.weight"], w[prefix+"pw2.bias"], finalOut, base*8, base*8, seqLen, 1, 0, 1)
	leakyReluInplace(finalOut)
}

func Predict(text string) []float32 {
	tokens := tokenize(text)
	seqLen := len(tokens)
	if seqLen == 0 {
		return nil
	}
	w := globalData.Weights
	biasF2, ok := w["features.2.bias"]
	if !ok || len(biasF2) == 0 {
		return nil
	}
	base := len(biasF2) / 8
	embDim := base * 8
	embW := w["embedding.weight"]
	bufA := alloc2D(embDim, seqLen)
	bufB := alloc2D(embDim, seqLen)
	step1 := alloc2D(embDim, seqLen)
	step2 := alloc2D(embDim, seqLen)
	for c := 0; c < embDim; c++ {
		for t := 0; t < seqLen; t++ {
			tok := tokens[t]
			bufA[c][t] = embW[tok*embDim+c]
		}
	}
	runTextCNN(bufA, "features.0.", seqLen, base, step1, step2, bufB)
	runTextCNN(bufB, "features.1.", seqLen, base, step1, step2, bufA)
	conv1d(bufA, w["features.2.weight"], w["features.2.bias"], bufB, embDim, embDim, seqLen, 3, 1, 1)
	leakyReluInplace(bufB)
	pooled := globalAvgPool(bufB)
	h1 := linear(pooled, w["regressor.0.weight"], w["regressor.0.bias"], base*4, embDim)
	for i := range h1 {
		if h1[i] < 0 {
			h1[i] *= 0.01
		}
	}
	numClasses := len(w["regressor.2.bias"])
	logits := linear(h1, w["regressor.2.weight"], w["regressor.2.bias"], numClasses, base*4)
	return softmax(logits)
}

func serveStatic(w http.ResponseWriter, name string) {
	data, err := templateFS.ReadFile("templates/" + name)
	if err != nil {
		http.Error(w, "not found", http.StatusNotFound)
		return
	}
	if name == "favicon.ico" {
		w.Header().Set("Content-Type", "image/x-icon")
	} else {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
	}
	w.Write(data)
}

type RateLimit struct {
	maxDelta int64
	add      int64
	time     int64
	mu       sync.Mutex
}

func NewRateLimit(maxBurstTokens, secondsPerToken int) *RateLimit {
	add := int64(1000 * secondsPerToken)
	return &RateLimit{
		time:     0,
		add:      add,
		maxDelta: add * int64(maxBurstTokens),
	}
}

func (rl *RateLimit) TryPoll(d int) bool {
	rl.mu.Lock()
	defer rl.mu.Unlock()

	now := time.Now().UnixMilli()
	if rl.time < now-rl.maxDelta {
		rl.time = now - rl.maxDelta
	}

	pending := rl.time + rl.add*int64(d)
	if pending > now {
		return false
	} else {
		rl.time = pending
		return true
	}
}

var (
	ipLimiters = make(map[string]*RateLimit)
	limiterMu  sync.Mutex
)

func getRateLimiter(ip string) *RateLimit {
	limiterMu.Lock()
	defer limiterMu.Unlock()
	if rl, exists := ipLimiters[ip]; exists {
		return rl
	}
	rl := NewRateLimit(10, 600)
	ipLimiters[ip] = rl
	return rl
}

func getClientIP(r *http.Request) string {
	if ip := r.Header.Get("CF-Connecting-IP"); ip != "" {
		return ip
	}
	return ""
}

func globalIPFilter(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ip := getClientIP(r)
		if ip == "" {
			http.Error(w, "", http.StatusPaymentRequired)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func main() {
	logFile, err := os.OpenFile("server.log", os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0666)
	if err != nil {
		fmt.Printf("Failed to open log file: %v\n", err)
		os.Exit(-1)
	}
	defer logFile.Close()
	log.SetOutput(io.MultiWriter(os.Stdout, logFile))

	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		serveStatic(w, "home.html")
	})
	mux.HandleFunc("/webui", func(w http.ResponseWriter, r *http.Request) {
		serveStatic(w, "webui.html")
	})
	mux.HandleFunc("/favicon.ico", func(w http.ResponseWriter, r *http.Request) {
		serveStatic(w, "favicon.ico")
	})
	mux.HandleFunc("/js/chart.umd.min.js", func(w http.ResponseWriter, r *http.Request) {
		serveStatic(w, "chart.umd.min.js")
	})
	mux.HandleFunc("/webui/api/classify", classifyHandler)

	srv := &http.Server{
		Addr:         ":81",
		Handler:      globalIPFilter(mux),
		ReadTimeout:  10 * time.Second,
		WriteTimeout: 10 * time.Second,
		IdleTimeout:  10 * time.Second,
	}

	log.Println("CatchGPT WebUI running on http://localhost:81")
	log.Fatal(srv.ListenAndServe())
}

type Result struct {
	Name string  `json:"name"`
	Prob float32 `json:"prob"`
}

func classifyHandler(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		json.NewEncoder(w).Encode(map[string]string{"error": "Method not allowed"})
		return
	}

	ip := getClientIP(r)
	if ip == "" {
		w.WriteHeader(http.StatusBadRequest)
		json.NewEncoder(w).Encode(map[string]string{"error": "IP header missing"})
		return
	}

	rl := getRateLimiter(ip)
	if !rl.TryPoll(1) {
		w.WriteHeader(http.StatusPaymentRequired)
		json.NewEncoder(w).Encode(map[string]string{"error": "请求过于频繁，请稍后再试"})
		log.Printf("[RateLimit Block] IP: %s | UA: %s\n", ip, r.UserAgent())
		return
	}

	var req struct {
		Text string `json:"text"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		json.NewEncoder(w).Encode(map[string]string{"error": "invalid JSON"})
		return
	}

	text := strings.ReplaceAll(req.Text, "\r\n", "\n")
	text = strings.TrimSpace(text)

	length := utf8.RuneCountInString(text)
	if length < 50 || length > 100000 {
		w.WriteHeader(http.StatusBadRequest)
		json.NewEncoder(w).Encode(map[string]string{"error": fmt.Sprintf("文本长度不符合要求，当前字符数：%d，必须在 50 到 100,000 之间", length)})
		return
	}

	probs := Predict(text)
	if probs == nil {
		w.WriteHeader(http.StatusInternalServerError)
		json.NewEncoder(w).Encode(map[string]string{"error": "prediction failed"})
		return
	}

	var results []Result
	for i, p := range probs {
		results = append(results, Result{
			Name: globalData.ModelNames[i],
			Prob: p,
		})
	}
	sort.Slice(results, func(i, j int) bool {
		return results[i].Prob > results[j].Prob
	})
	topResult := "unknown"
	if len(results) > 0 {
		topResult = fmt.Sprintf("%s (%.4f)", results[0].Name, results[0].Prob)
	}
	log.Printf("[Success] IP: %s | UA: %s | Top Result: %s | Text Length: %d\n", ip, r.UserAgent(), topResult, length)
	json.NewEncoder(w).Encode(map[string]interface{}{"results": results})
}
