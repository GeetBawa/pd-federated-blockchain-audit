// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// Tamper-evident audit log for federated learning rounds.
/// Stores only 32-byte hashes and small metadata, never patient data or model weights.
contract FLAudit {
    address public immutable coordinator;
    mapping(address => bool) public isSite;
    mapping(uint32 => mapping(address => bytes32)) public updateCommit; // round => site => SHA-256 of update
    uint32 public lastRound;   // last aggregated round (rounds are numbered from 1)
    bytes32 public chainHead;  // keccak256 hash chain over all aggregated rounds

    event SiteRegistered(address indexed site);
    event UpdateLogged(uint32 indexed round, address indexed site, bytes32 updateHash, uint32 nSamples);
    event AggregateLogged(uint32 indexed round, bytes32 globalHash, bytes32 updatesDigest, bytes32 chainHead);

    constructor() { coordinator = msg.sender; }

    function registerSite(address s) external {
        require(msg.sender == coordinator, "not coordinator");
        isSite[s] = true;
        emit SiteRegistered(s);
    }

    function logUpdate(uint32 round, bytes32 updateHash, uint32 nSamples) external {
        require(isSite[msg.sender], "not a registered site");
        require(round == lastRound + 1, "wrong round");
        require(updateHash != bytes32(0), "empty hash");
        require(updateCommit[round][msg.sender] == bytes32(0), "duplicate update");
        updateCommit[round][msg.sender] = updateHash;
        emit UpdateLogged(round, msg.sender, updateHash, nSamples);
    }

    function logAggregate(uint32 round, bytes32 globalHash, bytes32 updatesDigest) external {
        require(msg.sender == coordinator, "not coordinator");
        require(round == lastRound + 1, "wrong round");
        chainHead = keccak256(abi.encodePacked(chainHead, round, globalHash, updatesDigest));
        lastRound = round;
        emit AggregateLogged(round, globalHash, updatesDigest, chainHead);
    }
}
