import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def get_series(df, column, fallback=None):
    if column in df.columns:
        return df[column].values
    if fallback is not None:
        return fallback()
    print(f"[PLOT] Warning: missing column '{column}', filled with 0.")
    return np.zeros(len(df))


def quat_to_rpy(qw, qx, qy, qz):
    qnorm = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qnorm = np.where(qnorm > 1e-12, qnorm, 1.0)
    qw = qw / qnorm
    qx = qx / qnorm
    qy = qy / qnorm
    qz = qz / qnorm

    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def get_contact_force_xyz(df, body_name):
    cols = (
        f"{body_name}_contact_fx",
        f"{body_name}_contact_fy",
        f"{body_name}_contact_fz",
    )
    if all(c in df.columns for c in cols):
        return df[cols[0]].values, df[cols[1]].values, df[cols[2]].values
    return None


def get_joint_pos_vel(df, joint_idx, pos_col_candidates=None, vel_col_candidates=None):
    pos_col_candidates = pos_col_candidates or []
    vel_col_candidates = vel_col_candidates or []

    pos_series = None
    vel_series = None

    for col in pos_col_candidates:
        if col in df.columns:
            pos_series = df[col].values
            break
    for col in vel_col_candidates:
        if col in df.columns:
            vel_series = df[col].values
            break

    if pos_series is None:
        pos_series = get_series(df, f"qpos_{7 + joint_idx}")
    if vel_series is None:
        vel_series = get_series(df, f"qvel_{6 + joint_idx}")

    return pos_series, vel_series


def infer_g1_ankle_joint_indices(df):
    qpos_cols = [c for c in df.columns if c.startswith("qpos_")]
    nq = len(qpos_cols)
    # Default 29DOF G1 (no extra foot joints): nq = 7 (free) + 29 = 36
    # Tendon-replaced foot model adds 4 joints: nq = 7 + 33 = 40
    if nq >= 40:
        return {
            "left_pitch": 4,
            "left_roll": 5,
            "right_pitch": 12,  # shifted by +2 due to extra left foot joints
            "right_roll": 13,
        }
    if nq >= 36:
        return {
            "left_pitch": 4,
            "left_roll": 5,
            "right_pitch": 10,
            "right_roll": 11,
        }
    print(f"[PLOT] Warning: unexpected nq={nq}; using default ankle indices.")
    return {
        "left_pitch": 4,
        "left_roll": 5,
        "right_pitch": 10,
        "right_roll": 11,
    }


def plot_foot_contact(ax, df, time, side_prefix):
    legacy_body = f"{side_prefix}_ankle_roll_link"
    replaced_bodies = [
        f"{side_prefix}_L_metatarsal_bone",
        f"{side_prefix}_R_metatarsal_bone",
        f"{side_prefix}_foot_frame",
    ]

    def has_signal(vec, eps=1e-6):
        fx, fy, fz = vec
        return bool(np.any(np.abs(fx) > eps) or np.any(np.abs(fy) > eps) or np.any(np.abs(fz) > eps))

    part_forces = []
    for body in replaced_bodies:
        vec = get_contact_force_xyz(df, body)
        if vec is not None:
            part_forces.append((body, vec))

    using_replaced_foot = len(part_forces) > 0 and any(has_signal(vec) for _, vec in part_forces)
    if not using_replaced_foot:
        legacy_vec = get_contact_force_xyz(df, legacy_body)
        if legacy_vec is not None:
            part_forces = [(legacy_body, legacy_vec)]
        else:
            print(f"[PLOT] Warning: no contact-force columns found for {side_prefix} foot, filled with 0.")
            zero = np.zeros(len(df))
            part_forces = [(legacy_body, (zero, zero, zero))]

    labels = {
        f"{side_prefix}_L_metatarsal_bone": "L_metatarsal",
        f"{side_prefix}_R_metatarsal_bone": "R_metatarsal",
        f"{side_prefix}_foot_frame": "foot_frame",
        legacy_body: "ankle_roll_link",
    }
    base_colors = ["tab:blue", "tab:orange", "tab:green"]

    total_fx = np.zeros(len(df))
    total_fy = np.zeros(len(df))
    total_fz = np.zeros(len(df))
    for idx, (body, (fx, fy, fz)) in enumerate(part_forces):
        total_fx = total_fx + fx
        total_fy = total_fy + fy
        total_fz = total_fz + fz
        force_mag = np.sqrt(fx * fx + fy * fy + fz * fz)
        item_label = labels.get(body, body)
        color = base_colors[idx % len(base_colors)]
        ax.plot(time, force_mag, label=f"{item_label}_|F|", color=color, linestyle="-")

    ax.plot(time, total_fx, label="resultant_Fx", color="black", linestyle="-", linewidth=1.6)
    ax.plot(time, total_fy, label="resultant_Fy", color="black", linestyle="--", linewidth=1.6)
    ax.plot(time, total_fz, label="resultant_Fz", color="black", linestyle=":", linewidth=1.6)
    total_mag = np.sqrt(total_fx * total_fx + total_fy * total_fy + total_fz * total_fz)
    ax.plot(time, total_mag, label="resultant_|F|", color="black", linestyle="-.", linewidth=2.0)

    if len(total_mag) > 0:
        peak_idx = int(np.argmax(total_mag))
        peak_val = float(total_mag[peak_idx])
        peak_t = float(time[peak_idx])
        ax.scatter(time[peak_idx], total_mag[peak_idx], color="red", s=35, zorder=6)
        ax.annotate(
            f"peak |F|={peak_val:.1f} N\n@{peak_t:.2f} s",
            xy=(time[peak_idx], total_mag[peak_idx]),
            xytext=(10, 10),
            textcoords="offset points",
            fontsize=8,
            color="red",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="red", alpha=0.8),
        )

    side_name = "Left" if side_prefix == "left" else "Right"
    if using_replaced_foot:
        ax.set_title(f"{side_name} Foot Contact Force (Part |F| + Resultant)")
    else:
        ax.set_title(f"{side_name} Foot Contact Force (|F| + Resultant)")
    ax.set_ylabel("Force [N]")
    ax.legend(fontsize=8, ncol=2)


def compute_step_means(time, area_cm2, threshold_cm2=1.0, min_duration=0.05):
    if len(time) == 0:
        return []
    dt = float(np.median(np.diff(time))) if len(time) > 1 else 0.0
    in_contact = area_cm2 > threshold_cm2
    step_means = []
    start_idx = None
    for i, flag in enumerate(in_contact):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            end_idx = i
            duration = (end_idx - start_idx) * dt
            if duration >= min_duration:
                step_means.append(float(np.mean(area_cm2[start_idx:end_idx])))
            start_idx = None
    if start_idx is not None:
        end_idx = len(in_contact)
        duration = (end_idx - start_idx) * dt
        if duration >= min_duration:
            step_means.append(float(np.mean(area_cm2[start_idx:end_idx])))
    return step_means


def main(csv_file, png_file):
    if not os.path.exists(csv_file):
        print(f"Error: CSV file not found: {csv_file}")
        return

    df = pd.read_csv(csv_file)

    if "time" not in df.columns:
        time_step = 0.01
        df["time"] = np.arange(len(df)) * time_step

    time = df["time"].values

    # Base velocity
    base_vx = get_series(df, "base_vx", fallback=lambda: get_series(df, "qvel_0"))
    base_vy = get_series(df, "base_vy", fallback=lambda: get_series(df, "qvel_1"))
    base_vxy = get_series(df, "base_vxy", fallback=lambda: np.sqrt(base_vx * base_vx + base_vy * base_vy))

    ankle_idx = infer_g1_ankle_joint_indices(df)

    left_ankle_pitch_pos, left_ankle_pitch_vel = get_joint_pos_vel(
        df,
        joint_idx=ankle_idx["left_pitch"],
        pos_col_candidates=["left_ankle_pitch_pos"],
        vel_col_candidates=["left_ankle_pitch_vel"],
    )
    left_ankle_roll_pos, left_ankle_roll_vel = get_joint_pos_vel(
        df,
        joint_idx=ankle_idx["left_roll"],
        pos_col_candidates=["left_ankle_roll_pos"],
        vel_col_candidates=["left_ankle_roll_vel"],
    )
    right_ankle_pitch_pos, right_ankle_pitch_vel = get_joint_pos_vel(
        df,
        joint_idx=ankle_idx["right_pitch"],
        pos_col_candidates=["right_ankle_pitch_pos"],
        vel_col_candidates=["right_ankle_pitch_vel"],
    )
    right_ankle_roll_pos, right_ankle_roll_vel = get_joint_pos_vel(
        df,
        joint_idx=ankle_idx["right_roll"],
        pos_col_candidates=["right_ankle_roll_pos"],
        vel_col_candidates=["right_ankle_roll_vel"],
    )

    left_ankle_pitch_pos_deg = np.rad2deg(left_ankle_pitch_pos)
    left_ankle_roll_pos_deg = np.rad2deg(left_ankle_roll_pos)
    right_ankle_pitch_pos_deg = np.rad2deg(right_ankle_pitch_pos)
    right_ankle_roll_pos_deg = np.rad2deg(right_ankle_roll_pos)

    # Base Euler angles
    if all(c in df.columns for c in ["base_roll", "base_pitch", "base_yaw"]):
        base_roll = df["base_roll"].values
        base_pitch = df["base_pitch"].values
        base_yaw = df["base_yaw"].values
    elif all(c in df.columns for c in ["qpos_3", "qpos_4", "qpos_5", "qpos_6"]):
        base_roll, base_pitch, base_yaw = quat_to_rpy(
            df["qpos_3"].values, df["qpos_4"].values, df["qpos_5"].values, df["qpos_6"].values
        )
    else:
        print("[PLOT] Warning: missing base rpy columns, filled with 0.")
        base_roll = np.zeros(len(df))
        base_pitch = np.zeros(len(df))
        base_yaw = np.zeros(len(df))

    # Total power
    motor_total_power = get_series(df, "motor_total_power")
    left_support_area = get_series(df, "left_support_area") * 1e4
    right_support_area = get_series(df, "right_support_area") * 1e4
    left_step_means = compute_step_means(time, left_support_area)
    right_step_means = compute_step_means(time, right_support_area)
    all_step_means = left_step_means + right_step_means
    left_step_avg = float(np.mean(left_step_means)) if len(left_step_means) > 0 else 0.0
    right_step_avg = float(np.mean(right_step_means)) if len(right_step_means) > 0 else 0.0
    all_step_avg = float(np.mean(all_step_means)) if len(all_step_means) > 0 else 0.0

    fig, axes = plt.subplots(2, 4, figsize=(24, 9), sharex=True)

    # (1,1) Base vx, vy, vxy
    axes[0, 0].plot(time, base_vx, label="Vx", color="tab:blue")
    axes[0, 0].plot(time, base_vy, label="Vy", color="tab:orange")
    axes[0, 0].plot(time, base_vxy, label="Vxy", color="tab:green")
    vxy_mean = float(np.mean(base_vxy)) if len(base_vxy) > 0 else 0.0
    vxy_std = float(np.std(base_vxy)) if len(base_vxy) > 0 else 0.0
    vxy_cv = (vxy_std / (abs(vxy_mean) + 1e-9)) if len(base_vxy) > 0 else 0.0
    axes[0, 0].plot(time, np.full_like(base_vxy, vxy_mean), label="Vxy_mean", color="tab:purple", linestyle="--")
    axes[0, 0].set_title("Base Horizontal Velocity")
    axes[0, 0].set_ylabel("Velocity [m/s]")
    axes[0, 0].text(
        0.02, 0.98,
        f"mean(Vxy)={vxy_mean:.3f} m/s\nstd(Vxy)={vxy_std:.3f} m/s\nCV={vxy_cv:.3f}",
        transform=axes[0, 0].transAxes,
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.8),
    )
    axes[0, 0].legend()

    # (1,2) Ankle pitch/roll position and velocity
    ax_pos = axes[0, 1]
    ax_pos.plot(time, left_ankle_pitch_pos_deg, label="L_ankle_pitch_pos", color="tab:blue")
    ax_pos.plot(time, left_ankle_roll_pos_deg, label="L_ankle_roll_pos", color="tab:orange")
    ax_pos.plot(time, right_ankle_pitch_pos_deg, label="R_ankle_pitch_pos", color="tab:green")
    ax_pos.plot(time, right_ankle_roll_pos_deg, label="R_ankle_roll_pos", color="tab:red")
    # Velocity curves temporarily disabled.
    ax_pos.set_title("Ankle Pitch/Roll Position")
    ax_pos.set_ylabel("Position [deg]")
    lines_pos, labels_pos = ax_pos.get_legend_handles_labels()
    ax_pos.legend(lines_pos, labels_pos, fontsize=7, ncol=2)

    # (1,3) Base roll, pitch, yaw
    axes[0, 2].plot(time, base_roll, label="roll", color="tab:blue")
    axes[0, 2].plot(time, base_pitch, label="pitch", color="tab:orange")
    axes[0, 2].plot(time, base_yaw, label="yaw", color="tab:green")
    axes[0, 2].set_title("Base Euler Angles")
    axes[0, 2].set_ylabel("Angle [rad]")
    axes[0, 2].legend()

    # (2,1) Left foot contact force
    plot_foot_contact(axes[1, 0], df, time, "left")

    # (2,2) Right foot contact force
    plot_foot_contact(axes[1, 1], df, time, "right")

    # (1,4) Motor total power
    axes[0, 3].plot(time, motor_total_power, label="Total Power", color="tab:purple")
    power_mean_abs = float(np.mean(np.abs(motor_total_power))) if len(motor_total_power) > 0 else 0.0
    axes[0, 3].axhline(
        power_mean_abs,
        color="tab:brown",
        linestyle="--",
        linewidth=1.6,
        label=f"Mean |Power|={power_mean_abs:.2f} W",
    )
    if len(motor_total_power) > 0:
        p_peak_idx = int(np.argmax(motor_total_power))
        p_peak = float(motor_total_power[p_peak_idx])
        p_peak_t = float(time[p_peak_idx])
        axes[0, 3].scatter(time[p_peak_idx], motor_total_power[p_peak_idx], color="red", s=35, zorder=6)
        axes[0, 3].annotate(
            f"peak={p_peak:.2f} W\n@{p_peak_t:.2f} s",
            xy=(time[p_peak_idx], motor_total_power[p_peak_idx]),
            xytext=(10, 10),
            textcoords="offset points",
            fontsize=8,
            color="red",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="red", alpha=0.8),
        )
    axes[0, 3].set_title("Robot Total Power")
    axes[0, 3].set_ylabel("Power [W]")
    axes[0, 3].legend()

    # (2,3) Foot support area (convex hull)
    axes[1, 2].plot(time, left_support_area, label="Left support area", color="tab:blue")
    axes[1, 2].plot(time, right_support_area, label="Right support area", color="tab:orange")
    axes[1, 2].set_title("Foot Support Area (Convex Hull)")
    axes[1, 2].set_ylabel("Area [cm^2]")
    axes[1, 2].set_ylim(0.0, 120.0)
    axes[1, 2].legend()
    axes[1, 2].text(
        0.02, 0.98,
        f"step avg L={left_step_avg:.2f} (n={len(left_step_means)})\n"
        f"step avg R={right_step_avg:.2f} (n={len(right_step_means)})\n"
        f"step avg all={all_step_avg:.2f}",
        transform=axes[1, 2].transAxes,
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.8),
    )

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)

    axes[1, 3].axis("off")

    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 2].set_xlabel("Time [s]")

    plt.tight_layout()
    plt.savefig(png_file, dpi=150)
    plt.show()

    print(
        "[PLOT] Support area per-step mean (cm^2): "
        f"L={left_step_avg:.2f} (n={len(left_step_means)}), "
        f"R={right_step_avg:.2f} (n={len(right_step_means)}), "
        f"ALL={all_step_avg:.2f}"
    )


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python plot_joint_data.py joint_data.csv output.png")
        sys.exit(1)

    main(sys.argv[1], sys.argv[2])
