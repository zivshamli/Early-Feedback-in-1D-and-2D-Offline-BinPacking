
import torch
import torch.nn as nn

from Actor2D import Actor, select_action
from Critic2D import Critic


class TDEarlyFeedbackActorCritic2D:
    """
    TD(0) Actor-Critic with Early Feedback
    for Offline 2D Bin Packing.

    =====================================================
    REWARD FUNCTION
    =====================================================

    Intermediate reward:

        r_t =
            - delta_bins
            + alpha * delta_utilization
            + beta * delta_packing_density
            + mu * delta_stability

    The reward is calculated after every placement.

    =====================================================
    TD(0) TARGET
    =====================================================

    For intermediate transitions:

        target = r_t + gamma * V(next_state)

    For terminal transitions:

        target = r_t

    =====================================================
    IMPORTANT
    =====================================================

    - Early Feedback is provided after every placement.
    - TD(0) bootstrapping is performed using the Critic.
    - No additional terminal reward is added.
    - Actor and Critic use numerical state vectors.
    - Gradients are accumulated across chunks.
    - Optimizer steps are performed once per episode.
    """

    def __init__(
        self,
        actor_state_dim,
        critic_state_dim,
        alpha=100.0,
        beta=1.0,
        mu=1.0,
        gamma=1.0,
        lr_actor=1e-4,
        lr_critic=1e-3,
        device=None,
        gradient_chunk_size=20,
    ):

        # =================================================
        # Device Configuration
        # =================================================

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Using device:", self.device)

        # =================================================
        # Actor and Critic Networks
        # =================================================

        self.actor = Actor(actor_state_dim).to(self.device)

        self.critic = Critic(critic_state_dim).to(self.device)

        # =================================================
        # Optimizers
        # =================================================

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=lr_actor,
        )

        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=lr_critic,
        )

        # =================================================
        # Reward Parameters
        # =================================================

        self.alpha = alpha
        self.beta = beta
        self.mu = mu

        self.gamma = gamma

        # =================================================
        # Gradient Accumulation Configuration
        # =================================================

        self.gradient_chunk_size = max(
            1,
            gradient_chunk_size,
        )

        # =================================================
        # Gradient Statistics History
        # =================================================

        self.gradient_history = []

        self.gradient_variance_window = 100

    # =====================================================
    # EARLY FEEDBACK REWARD
    # =====================================================

    def calculate_early_reward(
        self,
        metrics_before,
        metrics_after,
    ):
        """
        Calculate intermediate reward based on
        changes in packing metrics.

        Reward:

            r_t =
                - delta_bins
                + alpha * delta_utilization
                + beta * delta_density
                + mu * delta_stability
        """

        # ---------------------------------------------
        # Calculate metric differences
        # ---------------------------------------------

        delta_bins = (
            metrics_after["bins_used"]
            - metrics_before["bins_used"]
        )

        delta_utilization = (
            metrics_after["utilization"]
            - metrics_before["utilization"]
        )

        delta_density = (
            metrics_after["packing_density"]
            - metrics_before["packing_density"]
        )

        delta_stability = (
            metrics_after["stability"]
            - metrics_before["stability"]
        )

        # ---------------------------------------------
        # Calculate Early Feedback Reward
        # ---------------------------------------------

        reward = (
            -delta_bins
            + self.alpha * delta_utilization
            + self.beta * delta_density
            + self.mu * delta_stability
        )

        return float(reward)

    # =====================================================
    # TERMINAL OBJECTIVE
    # =====================================================

    def calculate_terminal_reward(self, env):
        """
        Calculate the final packing objective.

        This value is used for reporting and comparison.

        It is NOT added again to the TD rewards,
        because the intermediate rewards represent
        changes in the same objective.
        """

        metrics = env.calculate_metrics()

        num_bins = metrics["bins_used"]

        utilization = metrics["utilization"]

        packing_density = metrics["packing_density"]

        stability = metrics["stability"]

        terminal_reward = (
            -num_bins
            + self.alpha * utilization
            + self.beta * packing_density
            + self.mu * stability
        )

        return float(terminal_reward), metrics

    # =====================================================
    # GENERATE EPISODE
    # =====================================================

    def generate_episode(self, env, episode=0):
        """
        Generate one complete episode.

        Early Feedback is calculated after every action.

        The Actor and Critic use numerical state vectors.
        """

        # ---------------------------------------------
        # Reset Environment
        # ---------------------------------------------

        env.reset()

        states = []

        next_states = []

        log_probs = []

        rewards = []

        dones = []

        episode_reward = 0.0

        done = False

        # ---------------------------------------------
        # Initial Metrics
        # ---------------------------------------------

        # Empty environment has no bins and
        # zero utilization, density and stability.

        metrics_before = {
            "bins_used": len(env.bins),
            "utilization": 0.0,
            "packing_density": 0.0,
            "stability": 0.0,
        }

        # =================================================
        # Episode Loop
        # =================================================

        while not done:

            # ---------------------------------------------
            # Select Action
            # ---------------------------------------------

            action, log_prob, state_tensor = select_action(
                self.actor,
                env,
                self.device,
                episode,
            )

            # ---------------------------------------------
            # Execute Action
            # ---------------------------------------------

            _, _, done, info = env.step(action)

            # ---------------------------------------------
            # Validate Action
            # ---------------------------------------------

            if info.get("invalid_action", False):

                raise RuntimeError(
                    f"Invalid action encountered: {action}"
                )

            # ---------------------------------------------
            # Calculate Metrics After Placement
            # ---------------------------------------------

            metrics_after = env.calculate_metrics()

            # ---------------------------------------------
            # Calculate Early Feedback
            # ---------------------------------------------

            reward = self.calculate_early_reward(
                metrics_before,
                metrics_after,
            )

            episode_reward += reward

            # ---------------------------------------------
            # Get Next State
            # ---------------------------------------------

            next_state_vector = env.get_state_vector()

            next_state_tensor = torch.as_tensor(
                next_state_vector,
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0).detach()

            # ---------------------------------------------
            # Store Transition
            # ---------------------------------------------

            states.append(
                state_tensor.detach()
            )

            next_states.append(
                next_state_tensor
            )

            log_probs.append(log_prob)

            rewards.append(float(reward))

            dones.append(bool(done))

            # ---------------------------------------------
            # Update Previous Metrics
            # ---------------------------------------------

            metrics_before = {
                "bins_used": metrics_after["bins_used"],
                "utilization": metrics_after["utilization"],
                "packing_density": metrics_after["packing_density"],
                "stability": metrics_after["stability"],
            }

        # =================================================
        # Calculate Final Objective
        # =================================================

        terminal_objective, final_metrics = (
            self.calculate_terminal_reward(env)
        )

        return {

            "states": states,

            "next_states": next_states,

            "log_probs": log_probs,

            "rewards": rewards,

            "dones": dones,

            "episode_reward": episode_reward,

            "terminal_reward": terminal_objective,

            "metrics": final_metrics,

            "num_steps": len(states),
        }

    # =====================================================
    # UPDATE ACTOR AND CRITIC
    # =====================================================

    def update(self, episode_data):
        """
        Perform TD(0) Actor-Critic update with Early Feedback.

        TD target:

            target = reward + gamma * V(next_state)

        Terminal target:

            target = reward

        Gradients are accumulated across chunks.

        Optimizer steps are performed once per episode.
        """

        states = episode_data["states"]

        next_states = episode_data["next_states"]

        log_probs = episode_data["log_probs"]

        rewards = episode_data["rewards"]

        dones = episode_data["dones"]

        num_steps = len(states)

        if num_steps == 0:

            return {
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "gradient_variance": 0.0,
                "gradient_norm": 0.0,
            }

        # =================================================
        # Reset Gradients
        # =================================================

        self.actor_optimizer.zero_grad(
            set_to_none=True
        )

        self.critic_optimizer.zero_grad(
            set_to_none=True
        )

        actor_loss_value = 0.0

        critic_loss_value = 0.0

        # =================================================
        # Process Transitions in Chunks
        # =================================================

        for start in range(
            0,
            num_steps,
            self.gradient_chunk_size,
        ):

            end = min(
                start + self.gradient_chunk_size,
                num_steps,
            )

            chunk_actor_loss = 0.0

            chunk_critic_loss = 0.0

            # ---------------------------------------------
            # Process Each Transition
            # ---------------------------------------------

            for t in range(start, end):

                state = states[t]

                next_state = next_states[t]

                reward = rewards[t]

                # -----------------------------------------
                # Current State Value
                # -----------------------------------------

                value = self.critic(state).squeeze()

                # -----------------------------------------
                # TD(0) Target with Early Feedback
                # -----------------------------------------

                if dones[t]:

                    # Terminal transition:
                    # Use the final intermediate reward.

                    target = torch.tensor(
                        reward,
                        dtype=torch.float32,
                        device=self.device,
                    )

                else:

                    # Intermediate transition:
                    # Use Early Feedback + Bootstrapping.

                    with torch.no_grad():

                        next_value = (
                            self.critic(next_state).squeeze()
                        )

                    target = (
                        reward
                        + self.gamma * next_value
                    )

                # -----------------------------------------
                # TD Error
                # -----------------------------------------

                td_error = target - value

                # -----------------------------------------
                # Actor Loss
                # -----------------------------------------

                actor_loss = (
                    -log_probs[t] * td_error.detach()
                )

                # -----------------------------------------
                # Critic Loss
                # -----------------------------------------

                critic_loss = td_error.pow(2)

                chunk_actor_loss += actor_loss

                chunk_critic_loss += critic_loss

                actor_loss_value += (
                    actor_loss.detach().item()
                )

                critic_loss_value += (
                    critic_loss.detach().item()
                )

            # ---------------------------------------------
            # Normalize by Total Episode Length
            # ---------------------------------------------

            chunk_actor_loss = (
                chunk_actor_loss / num_steps
            )

            chunk_critic_loss = (
                chunk_critic_loss / num_steps
            )

            # ---------------------------------------------
            # Accumulate Gradients
            # ---------------------------------------------

            chunk_actor_loss.backward()

            chunk_critic_loss.backward()

        # =================================================
        # GRADIENT STATISTICS
        # =================================================

        gradient_norm = 0.0

        gradient_variance = 0.0

        grads = []

        for parameter in self.actor.parameters():

            if parameter.grad is not None:

                grads.append(
                    parameter.grad.detach().flatten()
                )

        if len(grads) > 0:

            # ---------------------------------------------
            # Concatenate Actor Gradients
            # ---------------------------------------------

            current_gradient = torch.cat(grads)

            # ---------------------------------------------
            # Gradient Norm
            # ---------------------------------------------

            gradient_norm = (
                current_gradient.norm().item()
            )

            # ---------------------------------------------
            # Store Gradient on CPU
            # ---------------------------------------------

            current_gradient_cpu = (
                current_gradient.detach().cpu()
            )

            self.gradient_history.append(
                current_gradient_cpu
            )

            # ---------------------------------------------
            # Keep Latest 100 Episodes
            # ---------------------------------------------

            if (
                len(self.gradient_history)
                > self.gradient_variance_window
            ):

                self.gradient_history.pop(0)

            # ---------------------------------------------
            # Gradient Variance
            # ---------------------------------------------

            if len(self.gradient_history) > 1:

                gradient_matrix = torch.stack(
                    self.gradient_history
                )

                gradient_variance = (
                    gradient_matrix
                    .var(
                        dim=0,
                        unbiased=False,
                    )
                    .mean()
                    .item()
                )

        # =================================================
        # Optimizer Step
        # =================================================

        self.actor_optimizer.step()

        self.critic_optimizer.step()

        # =================================================
        # Return Update Statistics
        # =================================================

        return {

            "actor_loss": (
                actor_loss_value / num_steps
            ),

            "critic_loss": (
                critic_loss_value / num_steps
            ),

            "gradient_variance": gradient_variance,

            "gradient_norm": gradient_norm,
        }

    # =====================================================
    # TRAIN ONE EPISODE
    # =====================================================

    def train_episode(self, env, episode=0):
        """
        Generate an episode, update the networks,
        and return training metrics.
        """

        episode_data = self.generate_episode(
            env,
            episode,
        )

        update_metrics = self.update(
            episode_data
        )

        metrics = episode_data["metrics"]

        return {

            "reward": episode_data["episode_reward"],

            "terminal_reward": episode_data["terminal_reward"],

            "bins": metrics["bins_used"],

            "utilization": metrics["utilization"],

            "packing_density": metrics["packing_density"],

            "stability": metrics["stability"],

            "actor_loss": update_metrics["actor_loss"],

            "critic_loss": update_metrics["critic_loss"],

            "gradient_variance": (
                update_metrics["gradient_variance"]
            ),

            "gradient_norm": (
                update_metrics["gradient_norm"]
            ),
        }
