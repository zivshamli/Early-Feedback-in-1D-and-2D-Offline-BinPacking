
import random
import numpy as np
import torch
import pandas as pd
import gc

from Packlib2DLoader import PackLib2DLoader
from TDEarlyFeedBackAgent2D import TDEarlyFeedbackActorCritic2D
from TwoDBinPackingEnv import Offline2DBinPackingEnv
from MCAgent2D import MonteCarloActorCritic2D
from TD2DAgent import TDActorCritic2D


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ==================================================
# Evaluation
# ==================================================

def evaluate(agent, instances):

    results = []

    with torch.no_grad():

        for instance in instances:

            env = Offline2DBinPackingEnv(
                instance.items,
                instance.bin_width,
                instance.bin_height,
                max_items=200,
                stability_threshold=0.5,
                grid_size=1
            )

            episode_data = agent.generate_episode(
                env,
                episode=0
            )

            reward = episode_data["terminal_reward"]
            metrics = episode_data["metrics"]


            bins = len(env.bins)

            results.append({

                "instance": instance.name,

                "reward": reward,

                "bins": bins,

                "optimal_bins": instance.optimal_bins,

                "utilization": metrics["utilization"],

                "packing_density": metrics["packing_density"],

                "stability": metrics["stability"]

            })

            del env

            del episode_data

            gc.collect()

    return results


# ==================================================
# Validation metrics
# ==================================================

def validate(agent, validation_instances):

    results = evaluate(
        agent,
        validation_instances
    )

    utilizations = []

    gaps = []

    densities = []

    stabilities = []

    for r in results:

        utilizations.append(
            r["utilization"]
        )

        gap = (
            r["bins"] - r["optimal_bins"]
        ) / r["optimal_bins"]

        gaps.append(gap)

        densities.append(
            r["packing_density"]
        )

        stabilities.append(
            r["stability"]
        )

    return {

        "utilization": np.mean(utilizations),

        "packing_density": np.mean(densities),

        "stability": np.mean(stabilities),

        "optimality_gap": np.mean(gaps)

        


    }


# ==================================================
# Training
# ==================================================

def train(
    agent,
    train_instances,
    validation_instances,
    episodes,
    validation_interval=200
):

    history = []

    validation_history = []

    for episode in range(episodes):

        # =================================
        # Select random training instance
        # =================================

        instance = random.choice(train_instances)

        env = Offline2DBinPackingEnv(
            instance.items,
            instance.bin_width,
            instance.bin_height,
            max_items=200,
            stability_threshold=0.5,
            grid_size=1
        )

        # =================================
        # Generate episode
        # =================================

        episode_data = agent.generate_episode(
            env,
            episode
        )

        update_metrics = agent.update(episode_data)

        # Terminal reward and final environment metrics
        reward = episode_data["terminal_reward"]
        metrics = episode_data["metrics"]

        # Extract training metrics
        actor_loss = update_metrics["actor_loss"]
        critic_loss = update_metrics["critic_loss"]
        gradient_variance = update_metrics["gradient_variance"]
        gradient_norm = update_metrics["gradient_norm"]

        # Extract episode metrics
        bins = metrics["bins_used"]
        utilization = metrics["utilization"]
        packing_density = metrics["packing_density"]
        stability = metrics["stability"]

        history.append({
            "episode": episode,
            "instance": instance.name,
            "reward": reward,
            "bins": bins,
            "optimal_bins": instance.optimal_bins,
            "utilization": utilization,
            "packing_density": packing_density,
            "stability": stability,
            "actor_loss": actor_loss,
            "critic_loss": critic_loss,
            "gradient_variance": gradient_variance,
            "gradient_norm": gradient_norm
        })
        

        # =================================
        # Free memory
        # =================================

        
        del env

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # =================================
        # Validation
        # =================================

        if (
            episode % validation_interval == 0
            and episode != 0
        ):

            print("\nRunning Validation...")

            val = validate(
                agent,
                validation_instances
            )

            validation_history.append({

                "episode": episode,

                "utilization": val["utilization"],

                "optimality_gap": val["optimality_gap"],

                "packing_density": val["packing_density"],

                "stability": val["stability"]


            })

            print(
                "Validation Episode:",
                episode
            )

            print(
                "Validation Utilization:",
                val["utilization"]
            )

            print(
                "Validation Optimality Gap:",
                val["optimality_gap"]
            )
            print(
                "Validation Packing Density:",
                val["packing_density"]
            )
            print(
                "Validation Stability:",
                val["stability"]
            )

        # =================================
        # Training log
        # =================================

        print(
            "Episode:",
            episode,
            "Instance:",
            instance.name,
            "Reward:",
            reward,
            "Bins:",
            bins,
            "OPT:",
            instance.optimal_bins,
            "Util:",
            utilization,
            "Density:",
            packing_density,
            "Stability:",
            stability
        )

    return history, validation_history


# ==================================================
# Load Dataset
# ==================================================

loader = PackLib2DLoader(
    "packlib2"
)

loader.load()


# ==================================================
# Split Dataset
# ==================================================

train_instances, validation_instances, test_instances = (
    loader.train_val_test_split(
        test_size=0.2,
        val_size=0.1,
        seed=42
    )
)


print("Train:", len(train_instances))
print("Validation:", len(validation_instances))
print("Test:", len(test_instances))


# ==================================================
# Multiple Seeds
# ==================================================

seeds = [  1, 2, 3, 4, 5, 6, 7, 8, 9, 10,11, 12, 13, 14, 15, 16, 17, 18, 19, 20,21, 22, 23, 24, 42]

for seed in seeds:

    all_results = []

    print("\n===================")
    print("Seed:", seed)
    print("===================")

    set_seed(seed)

    # =================================
    # Determine state dimension
    # =================================

    dummy_env = Offline2DBinPackingEnv(
        train_instances[0].items,
        train_instances[0].bin_width,
        train_instances[0].bin_height,
        max_items=200,
        stability_threshold=0.5,
        grid_size=1
    )


    state_dim = len(
        dummy_env.get_state_vector()
    )

    del dummy_env
    gc.collect()


    
    # =================================
    # Initialize Monte Carlo Agent
    # =================================

    agent = MonteCarloActorCritic2D(
        actor_state_dim=state_dim,
        critic_state_dim=state_dim,
        alpha=30.0,
        beta=10.0,
        mu=2.0
    )

    agent_type = "MC_2D"

    print("Agent is MonteCarloActorCritic")
   

    '''
    #===============================
    # Initialize TD Agent
    #===============================
    agent=TDActorCritic2D(
        actor_state_dim=state_dim,
        critic_state_dim=state_dim,
        alpha=30.0,
        beta=10.0,
        mu=2.0
    )
    agent_type = "TD_2D"
    print("Agent is TDActorCritic")

    '''
    '''
    # =================================
    # Initialize TD with Early Feedback Agent
    # =================================

    agent = TDEarlyFeedbackActorCritic2D(
        actor_state_dim=state_dim,
        critic_state_dim=state_dim,
        alpha=30.0,
        beta=10.0,
        mu=2.0
    )
    agent_type = "TD_Early_Feedback_2D"
    print("Agent is TDEarlyFeedbackActorCritic")
    '''
    # =================================
    # Training
    # =================================

    train_history, validation_history = train(
        agent,
        train_instances,
        validation_instances,
        episodes=6000,
        validation_interval=200
    )

    # =================================
    # Test Evaluation
    # =================================

    test_results = evaluate(
        agent,
        test_instances
    )

    print("\nTest Results:")

    for result in test_results:

        print(
            f"Instance: {result['instance']}, "
            f"Reward: {result['reward']}, "
            f"Bins: {result['bins']}, "
            f"Optimal Bins: {result['optimal_bins']}, "
            f"Utilization: {result['utilization']}, "
            f"Packing Density: {result['packing_density']}, "
            f"Stability: {result['stability']}"
        )

    all_results.append({

        "seed": seed,

        "train_history": train_history,

        "validation_history": validation_history,

        "test_results": test_results

    })

    # =================================
    # Save Results
    # =================================

    pd.DataFrame(train_history).to_csv(
        f"{agent_type}_train_history_seed_{seed}.csv",
        index=False
    )

    pd.DataFrame(validation_history).to_csv(
        f"{agent_type}_validation_history_seed_{seed}.csv",
        index=False
    )

    pd.DataFrame(test_results).to_csv(
        f"{agent_type}_test_results_seed_{seed}.csv",
        index=False
    )

    # =================================
    # Cleanup
    # =================================

    del agent
    del train_history
    del validation_history
    del test_results

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gc.collect()


print("\nFinished - Results Saved")
