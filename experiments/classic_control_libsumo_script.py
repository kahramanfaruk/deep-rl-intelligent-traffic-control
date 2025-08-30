import os
import time
import wandb
import libsumo
from typing import Dict, List, Optional

class SumoSimulation:
    def __init__(self, config: Dict):
        """
        Optimized SUMO simulation environment.
        
        Parameters:
            config (dict): Configuration dictionary including:
                - sumocfg_file: Path to SUMO config
                - max_steps: Maximum simulation steps
                - project_name: W&B project name
                - run_name: Base run name
        """
        self.config = config
        self.simulation_started = False
        self.start_wall = 0
        
        # Optimization parameters
        self.log_frequency = 100      # Basic metrics every 100 steps
        self.full_log_frequency = 1000 # Full log every 1000 steps
        self.data_collection_freq = 10 # Detailed data every 10 steps
        self.max_steps = config.get('max_steps', 100000)
        
        # Caching
        self._allowed_speeds = {}
        self._last_vehicle_ids = []
        
        # Data storage
        self.simulation_data = {
            'vehicle_count': 0,
            'avg_speed': 0,
            'avg_waiting_time': 0,
            'stopped_vehicles': 0,
            'total_reward': 0,
            'step': 0
        }

    def _start_simulation(self):
        """Start SUMO with optimized settings."""
        if not os.path.exists(self.config["sumocfg_file"]):
            raise FileNotFoundError(f"Config file not found: {self.config['sumocfg_file']}")

        print(f"Starting optimized simulation for {self.config['run_name']}...")
        libsumo.start([
            "sumo", 
            "-c", self.config["sumocfg_file"],
            "--no-step-log",
            "--no-warnings",
            "--threads", "4",       # Use 4 CPU cores
            "--delay", "0",         # Remove artificial delay
            "--device.gpu", "true"  # Enable experimental GPU support
        ])
        self.simulation_started = True
        self.start_wall = time.time()

    def _collect_vehicle_data(self, step: int) -> Optional[Dict]:
        """
        Optimized vehicle data collection.
        Returns edge counts only when detailed collection is needed.
        """
        vehicle_ids = libsumo.vehicle.getIDList()
        if not vehicle_ids:
            return None
            
        # Basic metrics (always collected)
        self.simulation_data.update({
            'step': step,
            'vehicle_count': len(vehicle_ids)
        })
        
        # Only collect detailed data at specified frequency
        if step % self.data_collection_freq != 0:
            return None
            
        # Update cached allowed speeds for new vehicles
        new_vehicles = set(vehicle_ids) - set(self._last_vehicle_ids)
        for veh_id in new_vehicles:
            self._allowed_speeds[veh_id] = libsumo.vehicle.getAllowedSpeed(veh_id)
        self._last_vehicle_ids = vehicle_ids
        
        # Batch processing
        total_speed = 0
        total_waiting = 0
        stopped = 0
        edge_counts = {}
        rewards = []
        
        for veh_id in vehicle_ids:
            speed = libsumo.vehicle.getSpeed(veh_id)
            waiting = libsumo.vehicle.getAccumulatedWaitingTime(veh_id)
            edge = libsumo.vehicle.getRoadID(veh_id)
            
            total_speed += speed
            total_waiting += waiting
            if speed < 0.1:
                stopped += 1
                
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
            rewards.append(-1 if speed < self._allowed_speeds[veh_id] or waiting > 30 else 1)
        
        # Update metrics
        self.simulation_data.update({
            'avg_speed': total_speed / len(vehicle_ids),
            'avg_waiting_time': total_waiting / len(vehicle_ids),
            'stopped_vehicles': stopped,
            'total_reward': sum(rewards)
        })
        
        return edge_counts

    def _log_simulation_data(self, edge_counts: Dict, full_log: bool = False):
        """Optimized logging with frequency control."""
        if not full_log and self.simulation_data['step'] % self.log_frequency != 0:
            return
            
        log_data = {
            "step": self.simulation_data['step'],
            "vehicle_count": self.simulation_data['vehicle_count'],
            "avg_speed": self.simulation_data['avg_speed'],
            "avg_waiting_time": self.simulation_data['avg_waiting_time'],
            "stopped_vehicles": self.simulation_data['stopped_vehicles'],
            "total_reward": self.simulation_data['total_reward']
        }
        
        if full_log and edge_counts:
            log_data.update({f"edge/{edge}": count for edge, count in edge_counts.items()})
            
        if full_log and self.simulation_data['step'] % self.full_log_frequency == 0:
            vehicle_ids = libsumo.vehicle.getIDList()
            log_data["vehicle_table"] = wandb.Table(
                columns=["vehicle_id", "speed", "waiting_time"],
                data=[[vid, libsumo.vehicle.getSpeed(vid), 
                      libsumo.vehicle.getAccumulatedWaitingTime(vid)] 
                     for vid in vehicle_ids[:1000]]  # Limit to 1000 vehicles
            )
            
        wandb.log(log_data)

    def run_simulation(self, run_number: int):
        """Optimized simulation loop."""
        try:
            self.config["run_name"] = f"Optimized Control {run_number}"
            wandb.init(
                project=self.config["project_name"],
                name=self.config["run_name"],
                config=self.config
            )

            self._start_simulation()

            for step in range(self.max_steps):
                libsumo.simulationStep()
                
                edge_counts = self._collect_vehicle_data(step)
                
                # Progress reporting
                if step % 1000 == 0:
                    print(
                        f"[Step {step}] Vehicles: {self.simulation_data['vehicle_count']} | "
                        f"Avg Speed: {self.simulation_data['avg_speed']:.2f} | "
                        f"Stopped: {self.simulation_data['stopped_vehicles']}", 
                        end="\r"
                    )
                
                # Adaptive logging
                if step % self.log_frequency == 0:
                    self._log_simulation_data(edge_counts, full_log=False)
                if step % self.full_log_frequency == 0:
                    self._log_simulation_data(edge_counts, full_log=True)

        except Exception as e:
            print(f"\nSimulation error: {str(e)}")

        finally:
            if self.simulation_started:
                libsumo.close()
            wandb.finish()
            elapsed = time.time() - self.start_wall
            print(
                f"\nSimulation '{self.config['run_name']}' completed in "
                f"{elapsed:.2f} seconds ({elapsed/60:.2f} min)"
            )


# Optimized configuration
config = {
    "project_name": "sumo-optimized",
    "run_name": "Optimized Control",
    "sumocfg_file": "/home/faruk/anaconda3/envs/GenAI/lib/python3.11/site-packages/sumo/tools/game/cross.sumocfg",
    "net_file": "/home/faruk/anaconda3/envs/GenAI/lib/python3.11/site-packages/sumo/tools/game/cross/cross.net.xml",
    "route_file": "/home/faruk/anaconda3/envs/GenAI/lib/python3.11/site-packages/sumo/tools/game/cross/cross.rou.xml",
    "begin": 0,
    "max_steps": 100000,
    "description": "Optimized SUMO simulation"
}


if __name__ == "__main__":
    for i in range(1, 6):  # Run 5 optimized simulations
        sim = SumoSimulation(config)
        sim.run_simulation(i)

