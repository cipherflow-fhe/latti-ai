package core

import (
	"bufio"
	"bytes"
	"io"
	"strconv"
	"testing"
)

func TestSequentialInputDrainsChunksBeforeReadFromRequestsNext(t *testing.T) {
	raw := bytes.Repeat([]byte{1, 2, 3, 4, 5}, 500000)
	stream := startOutput(func(s *OutputStream) error {
		source := &inputSource{stream: s, id: "key", size: uint64(len(raw)), chunkBytes: 1024 * 1024}
		var output bytes.Buffer
		dst := bufio.NewWriterSize(&output, 64*1024)
		if _, err := io.CopyBuffer(dst, source, make([]byte, 1024*1024)); err != nil {
			return err
		}
		if err := dst.Flush(); err != nil {
			return err
		}
		if !bytes.Equal(output.Bytes(), raw) {
			t.Error("key bytes differ")
		}
		return nil
	})
	defer stream.Cancel()
	position := 0
	event := streamEvent(t, stream, nil)
	for event.Type != "done" {
		if event.Type != "need-input" {
			t.Fatal(event.Type, event.Err)
		}
		at, _ := strconv.Atoi(event.Offset)
		if at != position {
			t.Fatal("input was reread", at, position)
		}
		position += event.MaxBytes
		var err error
		event, err = stream.NextInput(nil, raw[at:position], position == len(raw))
		if err != nil {
			t.Fatal(err)
		}
	}
	if position != len(raw) {
		t.Fatal("incomplete key")
	}
}
