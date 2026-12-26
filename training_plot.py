from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


class TrainingPlot:
    def __init__(self, total_epochs, title_prefix="Pet breed classifier", show_live=True):
        self.total_epochs = total_epochs
        self.title_prefix = title_prefix
        self.epochs = []
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.unfreeze_epoch = None

        self.figure, (self.loss_axis, self.accuracy_axis) = plt.subplots(
            2, 1, sharex=True, figsize=(8.8, 6.2), layout="constrained"
        )
        self.title = self.figure.suptitle(f"{title_prefix} · 0/{total_epochs} epochs")

        (self.train_loss_line,) = self.loss_axis.plot(
            [], [], color="#5944a2", marker=".", label="Train loss"
        )
        (self.val_loss_line,) = self.loss_axis.plot(
            [], [], color="#c95b0c", marker=".", label="Val loss"
        )
        (self.train_acc_line,) = self.accuracy_axis.plot(
            [], [], color="#5944a2", marker=".", linestyle="--", label="Train acc"
        )
        (self.val_acc_line,) = self.accuracy_axis.plot(
            [], [], color="#007d70", marker=".", label="Val acc"
        )

        self.loss_axis.set_title("Loss", loc="left")
        self.loss_axis.set_ylabel("Cross-entropy")
        self.accuracy_axis.set_title("Accuracy", loc="left")
        self.accuracy_axis.set_ylabel("Accuracy")
        self.accuracy_axis.set_xlabel("Epoch")
        self.accuracy_axis.set_xlim(0.5, max(1.5, total_epochs + 0.5))
        self.accuracy_axis.set_ylim(0, 100)
        self.accuracy_axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        self.accuracy_axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
        for axis in (self.loss_axis, self.accuracy_axis):
            axis.grid(axis="y", alpha=0.3)
            axis.set_axisbelow(True)
            axis.legend(loc="best", frameon=True)

        self.live = show_live and (self.figure.canvas.required_interactive_framework is not None)
        if self.live:
            self.figure.canvas.manager.set_window_title("Pet breed training progress")
            plt.show(block=False)
            self.refresh()

    def mark_unfreeze(self, epoch):
        if self.unfreeze_epoch is not None:
            return
        self.unfreeze_epoch = epoch
        for axis in (self.loss_axis, self.accuracy_axis):
            axis.axvline(epoch - 0.5, color="#666666", linestyle=":", linewidth=1.2, alpha=0.8)

    def refresh(self):
        if self.live and plt.fignum_exists(self.figure.number):
            self.figure.canvas.flush_events()

    def update(self, epoch, train_loss, train_accuracy, val_loss, val_accuracy):
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.train_accuracies.append(train_accuracy * 100)
        self.val_accuracies.append(val_accuracy * 100)

        best_val = max(self.val_accuracies)
        self.title.set_text(
            f"{self.title_prefix} · epoch {epoch}/{self.total_epochs} · best val {best_val:.1f}%"
        )
        self.loss_axis.set_title(
            f"Loss · train {train_loss:.4f} | val {val_loss:.4f}", loc="left"
        )
        self.accuracy_axis.set_title(
            f"Accuracy · train {train_accuracy:.1%} | val {val_accuracy:.1%}", loc="left"
        )

        self.train_loss_line.set_data(self.epochs, self.train_losses)
        self.val_loss_line.set_data(self.epochs, self.val_losses)
        self.train_acc_line.set_data(self.epochs, self.train_accuracies)
        self.val_acc_line.set_data(self.epochs, self.val_accuracies)

        self.loss_axis.relim()
        self.loss_axis.autoscale_view(scalex=False)
        self.accuracy_axis.set_xlim(0.5, max(self.total_epochs, epoch) + 0.5)
        self.accuracy_axis.set_ylim(0, 100)

        if self.live and plt.fignum_exists(self.figure.number):
            self.figure.canvas.draw_idle()
            self.refresh()

    def save(self, path):
        self.figure.savefig(path, dpi=150)
