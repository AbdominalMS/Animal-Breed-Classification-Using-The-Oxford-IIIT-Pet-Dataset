from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


class TrainingPlot:
    def __init__(self, total_epochs):
        self.total_epochs = total_epochs
        self.epochs = []
        self.losses = []
        self.accuracies = []
        self.figure, (self.loss_axis, self.accuracy_axis) = plt.subplots(
            2, 1, sharex=True, figsize=(8.2, 5.8), layout="constrained"
        )
        self.title = self.figure.suptitle(f"Pet breed CNN training · 0/{total_epochs} epochs")
        self.loss_line, = self.loss_axis.plot([], [], color="#5944a2", marker=".")
        self.accuracy_line, = self.accuracy_axis.plot([], [], color="#007d70", marker=".")

        self.loss_axis.set_title("Training loss", loc="left")
        self.loss_axis.set_ylabel("Cross-entropy")
        self.accuracy_axis.set_title("Validation accuracy", loc="left")
        self.accuracy_axis.set_ylabel("Accuracy")
        self.accuracy_axis.set_xlabel("Epoch")
        self.accuracy_axis.set_xlim(0.5, total_epochs + 0.5)
        self.accuracy_axis.set_ylim(0, 100)
        self.accuracy_axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        self.accuracy_axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        for axis in (self.loss_axis, self.accuracy_axis):
            axis.grid(axis="y", alpha=0.3)
            axis.set_axisbelow(True)

        self.live = self.figure.canvas.required_interactive_framework is not None
        if self.live:
            self.figure.canvas.manager.set_window_title("CNN training progress")
            plt.show(block=False)
            self.refresh()

    def refresh(self):
        if self.live and plt.fignum_exists(self.figure.number):
            self.figure.canvas.flush_events()

    def update(self, epoch, loss, accuracy):
        self.epochs.append(epoch)
        self.losses.append(loss)
        self.accuracies.append(accuracy * 100)
        self.title.set_text(f"Pet breed CNN training · {epoch}/{self.total_epochs} epochs")
        self.loss_axis.set_title(f"Training loss · {loss:.4f}", loc="left")
        self.accuracy_axis.set_title(f"Validation accuracy · {accuracy:.1%}", loc="left")
        self.loss_line.set_data(self.epochs, self.losses)
        self.accuracy_line.set_data(self.epochs, self.accuracies)
        self.loss_axis.relim()
        self.loss_axis.autoscale_view(scalex=False)
        self.accuracy_axis.set_ylim(0, min(100, max(5, max(self.accuracies) * 1.12)))

        if self.live and plt.fignum_exists(self.figure.number):
            self.figure.canvas.draw_idle()
            self.refresh()

    def save(self, path):
        self.figure.savefig(path, dpi=150)
