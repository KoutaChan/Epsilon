package com.epsilon.prism.train;

import com.epsilon.prism.train.run.Worker;
import java.io.IOException;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;

/** 1 度に起こした子のプロセスの組。閉じると、全員に保存して終わるように伝え、終わるまで待つ。 */
final class ChildProcesses implements AutoCloseable {

  private final List<Process> processes = new ArrayList<>();

  /** 順に起こす。1 つでも起こせなければ、起こした物を止める。 */
  ChildProcesses(List<ProcessBuilder> commands) throws IOException, InterruptedException {
    try {
      for (ProcessBuilder command : commands) processes.add(command.start());
    } catch (IOException failure) {
      close();
      throw failure;
    }
  }

  boolean allAlive() {
    return processes.stream().allMatch(Process::isAlive);
  }

  /** 先頭のプロセスが、仕事を最後まで終えて自分から終わったか。閉じる前に見る。 */
  boolean firstFinished() {
    Process first = processes.getFirst();
    return !first.isAlive() && first.exitValue() == 0;
  }

  /** 先頭のプロセスが、仕事を保存して終わったか。全て終わった後に読む。 */
  boolean firstSaved() {
    return saved(processes.getFirst());
  }

  /** 全てのプロセスが、仕事を保存して終わったか。全て終わった後に読む。 */
  boolean allSaved() {
    return processes.stream().allMatch(ChildProcesses::saved);
  }

  private static boolean saved(Process process) {
    int exit = process.exitValue();
    return exit == 0 || exit == Worker.STOPPED;
  }

  /** プロセスごとの終了コード。全て終わった後に読む。 */
  List<Integer> exits() {
    return processes.stream().map(Process::exitValue).toList();
  }

  /** 待つ時間は全員で共有し、残った物は強制終了する。 */
  @Override
  public void close() throws IOException, InterruptedException {
    long end = System.nanoTime() + TimeUnit.SECONDS.toNanos(Worker.GRACE_SECONDS);
    try {
      for (Process process : processes) closeInput(process);
      for (Process process : processes) {
        process.waitFor(end - System.nanoTime(), TimeUnit.NANOSECONDS);
      }
    } finally {
      processes.forEach(Process::destroyForcibly);
    }
    for (Process process : processes) process.waitFor();
  }

  private static void closeInput(Process process) {
    try (OutputStream input = process.getOutputStream()) {
      // 閉じる事が、終わる合図になる。
    } catch (IOException ended) {
      // 既に終わったプロセスの入力は、閉じられなくてよい。
    }
  }
}
