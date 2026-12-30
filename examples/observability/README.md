# Prometheus demo

This example uses its own module and Go 1.26.0 or newer. From this directory run the following command.

```sh
go run . -duration=30s -qps=100
```

Open [the local metrics endpoint](http://127.0.0.1:2112/metrics) during the run. The writer targets the requested inserts per second while a second goroutine searches. Use a positive duration and QPS. The program creates its own temporary directory, commits at shutdown and prints the final engine statistics.

The endpoint binds to loopback. The implementation in [main.go](main.go) shows how a `vecgo.MetricsObserver` records operation latency, queue depth and memory use.
