// routescore reads JSONL {"prompt": "..."} on stdin and prints the gateway
// router's complexity score for each line, so the Python evaluation scores
// prompts with exactly the code the gateway runs.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"

	"github.com/srujaneenapati/pahara/internal/router"
)

func main() {
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	for sc.Scan() {
		var r struct {
			Prompt string `json:"prompt"`
		}
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		fmt.Fprintf(w, "%.4f\n", router.Score(r.Prompt, r.Prompt, 1).Score)
	}
	if err := sc.Err(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
