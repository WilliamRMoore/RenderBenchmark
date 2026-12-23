package main

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
)

func main() {
	var shmName string
	scenePath := "assets/test_scene.rbscene"
	cmdFD := -1
	ackFD := -1
	threads := uint32(1)

	args := os.Args[1:]
	for i := 0; i < len(args); i++ {
		next := func() string {
			if i+1 >= len(args) {
				os.Exit(2)
			}
			i++
			return args[i]
		}
		switch args[i] {
		case "--shm":
			shmName = next()
		case "--cmd-fd":
			v, err := strconv.Atoi(next())
			if err != nil {
				fmt.Fprintf(os.Stderr, "go worker: invalid --cmd-fd: %v\n", err)
				os.Exit(2)
			}
			cmdFD = v
		case "--ack-fd":
			v, err := strconv.Atoi(next())
			if err != nil {
				fmt.Fprintf(os.Stderr, "go worker: invalid --ack-fd: %v\n", err)
				os.Exit(2)
			}
			ackFD = v
		case "--threads":
			v, err := strconv.ParseUint(next(), 10, 32)
			if err != nil {
				fmt.Fprintf(os.Stderr, "go worker: invalid --threads: %v\n", err)
				os.Exit(2)
			}
			threads = uint32(v)
		case "--scene":
			scenePath = next()
		}
	}

	if shmName == "" || cmdFD < 0 || ackFD < 0 {
		fmt.Fprintln(os.Stderr, "go worker: missing --shm/--cmd-fd/--ack-fd")
		os.Exit(1)
	}

	if threads == 0 {
		threads = uint32(runtime.NumCPU())
	}

	shm, err := openShmClient(shmName, cmdFD, ackFD)
	if err != nil {
		fmt.Fprintf(os.Stderr, "go worker: shm open failed: %v\n", err)
		os.Exit(1)
	}
	defer shm.Close()

	sc, err := loadScene(scenePath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "go worker: scene load failed: %v\n", err)
		os.Exit(1)
	}

	pool := newThreadPool(threads)
	defer pool.Close()

	// Hint GC to stay quiet once startup allocations are complete.
	runtime.GC()

	renderer := newRenderer(sc, shm.Width, shm.Height, shm.Stride, pool.ThreadCount)

	var cmd RbCmd
	var ack RbAck
	var stats RenderStats
	for {
		ok, err := shm.ReadCmd(&cmd)
		if err != nil || !ok {
			break
		}
		if cmd.Type == rbCmdQuit {
			break
		}
		if cmd.Type != rbCmdRender {
			continue
		}

		bufIdx := cmd.WriteBufIdx & 1
		renderer.RenderFrame(sc, shm.header, pool, shm.FramebufferU32(bufIdx), &stats)

		ack.Type = rbAckDone
		ack.WriteBufIdx = bufIdx
		ack.FrameIndex = cmd.FrameIndex
		ack.TotalNS = stats.TotalNS
		ack.ClearNS = stats.ClearNS
		ack.GeomNS = stats.GeomNS
		ack.RasterNS = stats.RasterNS
		ack.FXAANS = stats.FXAANS
		ack.ArenaPeakBytes = stats.ArenaPeakBytes

		shm.header.WorkerRenderNS = stats.TotalNS
		shm.header.WorkerArenaPeakBytes = stats.ArenaPeakBytes

		if err := shm.WriteAck(&ack); err != nil {
			break
		}
	}
}
